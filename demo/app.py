"""Text-to-image demo: type a prompt, pick a model, see the image.

Run from anywhere:  python demo/app.py
Delete the whole demo/ folder to remove it; nothing else in the repo depends on it.
Settings below are copied from the milestone 3 notebooks.
"""
import os
from pathlib import Path

import gradio as gr
import pandas as pd
import torch
import torch.nn as nn
from diffusers import (AmusedPipeline, EulerAncestralDiscreteScheduler, LDMTextToImagePipeline,
                       PNDMScheduler, StableDiffusionPipeline)
from transformers import AutoModel, AutoTokenizer

M3 = Path(__file__).resolve().parent.parent / "outputs" / "milestone_3"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
DTYPE = torch.float16 if DEVICE.type == "cuda" else torch.float32
SD_REPOS = ["stable-diffusion-v1-5/stable-diffusion-v1-5", "sd-legacy/stable-diffusion-v1-5",
            "CompVis/stable-diffusion-v1-4"]
CLIP_REPO, MAX_TOKENS, GUIDANCE = "openai/clip-vit-large-patch14", 77, 7.5

# name -> settings (same values as milestone-3-render-models / train-*-adapter notebooks)
MODELS = {
    "SD 1.5 baseline (PNDM, 50 steps)": dict(kind="sd", sampler="pndm", steps=50, layer="last"),
    "SD 1.5 tuned (Euler-a, 30 steps)": dict(kind="sd", sampler="euler_a", steps=30, layer="last"),
    "SD 1.5 tuned + clip-skip 2": dict(kind="sd", sampler="euler_a", steps=30, layer="penultimate"),
    "BERT adapter (trained)": dict(kind="adapter", text="google-bert/bert-base-uncased", weights="bert_to_clip.pt"),
    "GPT-2 adapter (trained)": dict(kind="adapter", text="openai-community/gpt2", weights="gpt2_to_clip.pt"),
    "LDM-BERT (256px, 50 steps)": dict(kind="ldm"),
    "aMUSEd (256px, 12 steps)": dict(kind="amused"),
}


class TextToClip(nn.Module):  # copied from milestone-3-train-*-adapter; keys must match the .pt files
    def __init__(self, dim=768, layers=2, heads=8):
        super().__init__()
        self.inp = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, dim))
        self.pos = nn.Parameter(torch.zeros(1, MAX_TOKENS, dim))
        block = nn.TransformerEncoderLayer(dim, heads, 4 * dim, dropout=0.0, activation="gelu",
                                           batch_first=True, norm_first=True)
        self.body = nn.TransformerEncoder(block, layers, enable_nested_tensor=False)
        self.out = nn.Linear(dim, dim)
        self.register_buffer("base", torch.zeros(1, MAX_TOKENS, dim))  # filled from the .pt

    def forward(self, states, mask):
        h = self.body(self.inp(states.float()) + self.pos, src_key_padding_mask=~mask)
        return self.base + self.out(h)


_sd = {}      # the shared SD 1.5 pipeline, loaded once
_other = {}   # LDM / aMUSEd pipelines, loaded once


def get_sd():
    if "pipe" not in _sd:
        errors = []
        for repo in SD_REPOS:
            try:
                pipe = StableDiffusionPipeline.from_pretrained(
                    repo, torch_dtype=DTYPE, safety_checker=None, requires_safety_checker=False)
                break
            except Exception as exc:
                errors.append(f"{repo}: {exc}")
        else:
            raise RuntimeError("no SD repo loadable: " + "; ".join(errors))
        pipe = pipe.to(DEVICE)
        pipe.set_progress_bar_config(disable=True)
        pipe.vae.enable_slicing()
        _sd["pipe"], _sd["base_cfg"] = pipe, dict(pipe.scheduler.config)
        _sd["tok"] = pipe.tokenizer
        _sd["enc"] = pipe.text_encoder
    return _sd["pipe"]


def get_other(kind):
    if kind not in _other:
        _other.clear()  # keep one extra pipeline at most; 8 GB cards spill to system RAM and crawl otherwise
        if DEVICE.type == "cuda":
            torch.cuda.empty_cache()
        cls, repo = ((LDMTextToImagePipeline, "CompVis/ldm-text2im-large-256") if kind == "ldm"
                     else (AmusedPipeline, "amused/amused-256"))
        p = cls.from_pretrained(repo, torch_dtype=DTYPE).to(DEVICE)
        p.set_progress_bar_config(disable=True)
        _other[kind] = p
    return _other[kind]


def preload():
    # SD 1.5 + both adapters stay resident; LDM/aMUSEd load on first pick (one at a time)
    get_sd()
    for cfg in MODELS.values():
        if cfg["kind"] == "adapter":
            adapter_embeds("warm up", cfg)
    print("all models loaded")


def clip_embeds(prompt, layer):
    tok, enc = _sd["tok"], _sd["enc"]
    ids = tok([prompt], padding="max_length", max_length=MAX_TOKENS, truncation=True,
              return_tensors="pt").input_ids.to(DEVICE)
    with torch.no_grad():
        out = enc(input_ids=ids, output_hidden_states=True)
        if layer == "last":
            return out.last_hidden_state
        return enc.text_model.final_layer_norm(out.hidden_states[-2])


def adapter_embeds(prompt, cfg):
    key = cfg["weights"]
    if key not in _sd:
        ad = TextToClip().to(DEVICE)
        ad.load_state_dict(torch.load(M3 / "adapter" / key, map_location=DEVICE))
        tok = AutoTokenizer.from_pretrained(cfg["text"])
        tok.pad_token = tok.pad_token or tok.eos_token  # GPT-2 has no pad token
        _sd[key] = (ad.eval(), tok, AutoModel.from_pretrained(cfg["text"]).to(DEVICE).eval())
    ad, tok, enc = _sd[key]
    t = tok([prompt], padding="max_length", max_length=MAX_TOKENS, truncation=True,
            return_tensors="pt").to(DEVICE)
    with torch.no_grad():
        # training stored text states as fp16, so round-trip the same way
        return ad(enc(**t).last_hidden_state.half().float(), t["attention_mask"].bool()), ad.base


def generate(prompt, model_name, seed):
    prompt = (prompt or "").strip()
    if not prompt:
        raise gr.Error("Type a prompt first.")
    cfg = MODELS[model_name]
    gen = torch.Generator(device="cpu").manual_seed(int(seed))
    if cfg["kind"] in ("sd", "adapter"):
        if _other:
            _other.clear()
            torch.cuda.empty_cache() if DEVICE.type == "cuda" else None
        pipe = get_sd()
        sched = PNDMScheduler if cfg.get("sampler") == "pndm" else EulerAncestralDiscreteScheduler
        pipe.scheduler = sched.from_config(_sd["base_cfg"], timestep_spacing="leading")
        steps = cfg.get("steps", 30)
        if cfg["kind"] == "sd":
            cond, neg = clip_embeds(prompt, cfg["layer"]), clip_embeds("", cfg["layer"])
        else:
            cond, neg = adapter_embeds(prompt, cfg)  # negative = the adapter's empty-prompt base
        lat = torch.randn((1, 4, 64, 64), generator=gen).to(DEVICE, DTYPE)
        return pipe(prompt_embeds=cond.to(DTYPE), negative_prompt_embeds=neg.to(DTYPE), latents=lat,
                    generator=gen, num_inference_steps=steps, guidance_scale=GUIDANCE,
                    height=512, width=512).images[0]
    p = get_other(cfg["kind"])
    if cfg["kind"] == "ldm":
        return p(prompt=[prompt], height=256, width=256, num_inference_steps=50,
                 guidance_scale=GUIDANCE, generator=gen).images[0]
    return p(prompt=[prompt], num_inference_steps=12, guidance_scale=GUIDANCE, generator=gen).images[0]


# ---- gallery of already-rendered images (no GPU needed) ----
GALLERY = {d.name: d for d in sorted((M3 / "images").glob("*")) if d.is_dir()}
CAPS = {}
_csv = M3 / "tables" / "m3_clip_per_image.csv"
if _csv.is_file():
    df = pd.read_csv(_csv, usecols=["idx", "caption"]).drop_duplicates("idx")
    CAPS = dict(zip(df["idx"], df["caption"]))


def show_saved(idx, picked):
    idx = int(idx)
    imgs = [(str(GALLERY[n] / f"{idx:03d}.png"), n) for n in picked if (GALLERY[n] / f"{idx:03d}.png").is_file()]
    return CAPS.get(idx, ""), imgs


with gr.Blocks(title="Text-to-image models") as demo:
    gr.Markdown("# Text-to-image: compare the models")
    with gr.Tab("Generate live"):
        gr.Markdown(f"Running on **{DEVICE.type}**. Models are preloaded at startup, so each call only runs generation.")
        with gr.Row():
            with gr.Column():
                prompt = gr.Textbox(label="Prompt", value="a dog sitting on a couch next to a window")
                model = gr.Dropdown(list(MODELS), value=list(MODELS)[1], label="Model")
                seed = gr.Number(value=42, precision=0, label="Seed (same seed = same starting noise)")
                go = gr.Button("Generate", variant="primary")
            out = gr.Image(label="Result")
        go.click(generate, [prompt, model, seed], out)
    with gr.Tab("Saved renders (milestone 3)"):
        idx = gr.Slider(0, 499, value=0, step=1, label="Caption index")
        which = gr.CheckboxGroup(list(GALLERY), value=list(GALLERY)[:5], label="Configs")
        cap, gal = gr.Textbox(label="Caption", interactive=False), gr.Gallery(columns=4, height=520)
        for c in (idx, which):
            c.change(show_saved, [idx, which], [cap, gal])
        demo.load(show_saved, [idx, which], [cap, gal])

if __name__ == "__main__":
    if os.environ.get("PRELOAD", "1") == "1":
        preload()
    demo.launch()  # pass share=True for a public link
