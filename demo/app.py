"""Text-to-image demo: type a prompt, pick a model, see the image.

Run from anywhere:  python demo/app.py
On Kaggle: paste this file into one cell of a GPU (T4) notebook with Internet on, attach a dataset
holding outputs/milestone_3/ (at least adapter/*.pt), run the cell, open the printed gradio.live link.
Delete the whole demo/ folder to remove it; nothing else in the repo depends on it.
Settings below are copied from the milestone 3 notebooks.
"""
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ON_KAGGLE = Path("/kaggle/input").is_dir()
if ON_KAGGLE:  # Kaggle's image lacks these; locally uv installs them
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "gradio", "torch-fidelity"], check=True)

import gradio as gr
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from diffusers import (AmusedPipeline, EulerAncestralDiscreteScheduler, LDMTextToImagePipeline,
                       PNDMScheduler, StableDiffusionPipeline)
from PIL import Image
from torchmetrics.functional.multimodal.clip_score import _clip_score_update
from torchmetrics.image.inception import InceptionScore
from torchmetrics.multimodal.clip_score import CLIPScore
from transformers import AutoModel, AutoTokenizer, BertTokenizer, CLIPTokenizer

# https://www.kaggle.com/datasets/kudupudinikhil/milestone-4-dataset (milestone_3_kaggle.zip: adapter/ + tables/)
KAGGLE_M3 = Path("/kaggle/input/datasets/kudupudinikhil/milestone-4-dataset/milestone_3")


def find_m3():
    # M3_DIR wins; else the repo's outputs/; else, on Kaggle, wherever an attached dataset holds the adapters
    if os.environ.get("M3_DIR"):
        return Path(os.environ["M3_DIR"])
    if "__file__" in globals():  # undefined when pasted into a notebook cell
        local = Path(__file__).resolve().parent.parent / "outputs" / "milestone_3"
        if local.is_dir():
            return local
    if KAGGLE_M3.is_dir():
        return KAGGLE_M3
    hits = sorted(Path("/kaggle/input").glob("**/adapter/bert_to_clip.pt")) if ON_KAGGLE else []
    return hits[0].parent.parent if hits else Path("outputs/milestone_3")


M3 = find_m3()
print(f"milestone 3 outputs: {M3} ({'found' if M3.is_dir() else 'missing: adapters and gallery disabled'})")
DEVICE = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
DTYPE = torch.float16 if DEVICE.type == "cuda" else torch.float32
N_GPU = torch.cuda.device_count()
# SD 1.5 + adapters on GPU 0; LDM / aMUSEd on GPU 1 when there is one (Kaggle's 2x T4), so both halves run at once
OTHER_DEVICE = torch.device("cuda:1") if N_GPU > 1 else DEVICE
# every model fits in VRAM at once (~2x16 GB, or one 16 GB card); 8 GB cards keep one of LDM/aMUSEd at a time
ROOMY = N_GPU > 1 or (N_GPU == 1 and torch.cuda.get_device_properties(0).total_memory > 12e9)
SD_REPOS = ["stable-diffusion-v1-5/stable-diffusion-v1-5", "sd-legacy/stable-diffusion-v1-5",
            "CompVis/stable-diffusion-v1-4"]
CLIP_REPO, MAX_TOKENS, GUIDANCE = "openai/clip-vit-large-patch14", 77, 7.5
SD_GUIDANCE = 5.0  # SD 1.5 and its adapters: best FID at equal CLIP in the 1000-caption guidance sweep; LDM/aMUSEd keep 7.5
LDM_REPO, AMUSED_REPO = "CompVis/ldm-text2im-large-256", "amused/amused-256"
JUDGE_REPO, COMMON_RES = "openai/clip-vit-base-patch32", 256  # same judge and IS resolution as the evaluation notebook

# name -> settings (same values as 05_milestone_3_render_models / 07-08 train_*_adapter notebooks);
# config = the row name in outputs/milestone_3/tables/m3_metrics.csv
MODELS = {
    "SD 1.5 baseline (PNDM, 50 steps)": dict(kind="sd", sampler="pndm", steps=50, layer="last", config="sd_baseline"),
    "SD 1.5 tuned (Euler-a, 30 steps)": dict(kind="sd", sampler="euler_a", steps=30, layer="last", config="sd_tuned"),
    "SD 1.5 tuned + clip-skip 2": dict(kind="sd", sampler="euler_a", steps=30, layer="penultimate",
                                       config="sd_tuned_clipskip2"),
    "BERT adapter (trained)": dict(kind="adapter", text="google-bert/bert-base-uncased", weights="bert_to_clip.pt",
                                   config="sd_bert_adapter"),
    "GPT-2 adapter (trained)": dict(kind="adapter", text="openai-community/gpt2", weights="gpt2_to_clip.pt",
                                    config="sd_gpt2_adapter"),
    "LDM-BERT (256px, 50 steps)": dict(kind="ldm", config="ldm_bert"),
    "aMUSEd (256px, 12 steps)": dict(kind="amused", config="amused"),
}

# outputs/ is optional: adapter models need their trained .pt, so drop them when it's absent
MODELS = {k: v for k, v in MODELS.items() if v["kind"] != "adapter" or (M3 / "adapter" / v["weights"]).is_file()}


class TextToClip(nn.Module):  # copied from notebooks 07/08 (train_*_adapter); keys must match the .pt files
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
        if not ROOMY:
            _other.clear()  # keep one extra pipeline at most; 8 GB cards spill to system RAM and crawl otherwise
            if DEVICE.type == "cuda":
                torch.cuda.empty_cache()
        cls, repo = (LDMTextToImagePipeline, LDM_REPO) if kind == "ldm" else (AmusedPipeline, AMUSED_REPO)
        p = cls.from_pretrained(repo, torch_dtype=DTYPE).to(OTHER_DEVICE)
        p.set_progress_bar_config(disable=True)
        _other[kind] = p
    return _other[kind]


def preload():
    # SD 1.5 + both adapters stay resident; LDM/aMUSEd too when ROOMY, else they load on first pick (one at a time)
    get_sd()
    for cfg in MODELS.values():
        if cfg["kind"] == "adapter":
            adapter_embeds("warm up", cfg)
        elif cfg["kind"] in ("ldm", "amused") and ROOMY:
            get_other(cfg["kind"])
    for i in range(N_GPU):
        print(f"cuda:{i} {torch.cuda.memory_allocated(i) / 1e9:.1f} GB allocated")
    print("all models loaded" if ROOMY else "SD + adapters loaded; LDM/aMUSEd load on first use")


def clip_embeds(prompt, layer):
    tok, enc = _sd["tok"], _sd["enc"]
    ids = tok([prompt], padding="max_length", max_length=MAX_TOKENS, truncation=True,
              return_tensors="pt").input_ids.to(DEVICE)
    with torch.no_grad():
        out = enc(input_ids=ids, output_hidden_states=True)
        if layer == "last":
            return out.last_hidden_state
        # transformers 4 nests the layer norm under .text_model; transformers 5 does not (same as the notebooks)
        return getattr(enc, "text_model", enc).final_layer_norm(out.hidden_states[-2])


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
        if _other and not ROOMY:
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
                    generator=gen, num_inference_steps=steps, guidance_scale=SD_GUIDANCE,
                    height=512, width=512).images[0]
    p = get_other(cfg["kind"])
    if cfg["kind"] == "ldm":
        return p(prompt=[prompt], height=256, width=256, num_inference_steps=50,
                 guidance_scale=GUIDANCE, generator=gen).images[0]
    return p(prompt=[prompt], num_inference_steps=12, guidance_scale=GUIDANCE, generator=gen).images[0]


# ---- prompt length and scores ----
_toks, _judge = {}, {}


def token_info(prompt, model_name):
    # every model here truncates its prompt at 77 tokens of its own tokenizer
    cfg = MODELS[model_name]
    cls, repo, sub = {"sd": (CLIPTokenizer, CLIP_REPO, ""), "ldm": (BertTokenizer, LDM_REPO, "tokenizer"),
                      "amused": (CLIPTokenizer, AMUSED_REPO, "tokenizer"),
                      "adapter": (AutoTokenizer, cfg.get("text"), "")}[cfg["kind"]]
    if repo not in _toks:
        _toks[repo] = cls.from_pretrained(repo, subfolder=sub)
    n = len(_toks[repo](prompt or "").input_ids)
    over = f" - **over the limit**, everything past token {MAX_TOKENS} is ignored" if n > MAX_TOKENS else ""
    return f"Prompt length: **{n} / {MAX_TOKENS} tokens** (start/end tokens included){over}"


def tensor_output(fn):  # newer transformers return a model output where torchmetrics expects a tensor
    def wrapped(*args, **kwargs):
        out = fn(*args, **kwargs)
        return out if torch.is_tensor(out) else out.pooler_output
    return wrapped


def get_judge():
    # shortcut: judges run on CPU so they don't take VRAM from SD on 8 GB cards; move to DEVICE if scoring is slow
    if not _judge:
        clip = CLIPScore(model_name_or_path=JUDGE_REPO)
        clip.model.get_image_features = tensor_output(clip.model.get_image_features)
        clip.model.get_text_features = tensor_output(clip.model.get_text_features)
        _judge["clip"], _judge["is"] = clip, InceptionScore(normalize=True, splits=1)
    return _judge["clip"], _judge["is"]


BENCH = {}
if (M3 / "tables" / "m3_metrics.csv").is_file():
    BENCH = pd.read_csv(M3 / "tables" / "m3_metrics.csv").query("group == 'models'").set_index("config").to_dict("index")


@torch.no_grad()
def clip_score(img, prompt):
    clip, _ = get_judge()
    native = torch.from_numpy(np.array(img)).permute(2, 0, 1)
    score, _ = _clip_score_update([native], [prompt.strip()], clip.model, clip.processor)
    return float(score) / 100


@torch.no_grad()
def generate_and_score(prompt, model_name, seed, history):
    img = generate(prompt, model_name, seed).convert("RGB")
    _, inception = get_judge()
    score = clip_score(img, prompt)
    small = img if img.size == (COMMON_RES, COMMON_RES) else img.resize((COMMON_RES, COMMON_RES), Image.BICUBIC)
    imgs = history.get(model_name, []) + [torch.from_numpy(np.array(small)).permute(2, 0, 1)]
    history = {**history, model_name: imgs}
    # IS describes a set (one image always scores exactly 1.0), so score this model's session images together
    # shortcut: re-runs Inception over every session image each click; cache per-image logits if sessions get long
    inception.reset()
    inception.update(torch.stack(imgs).float().div(255))
    is_mean = float(inception.compute()[0])
    lines = [f"**CLIP score** (this image vs. prompt, ViT-B/32): **{score:.4f}**",
             f"**Inception Score** ({len(imgs)} image(s) from this model this session): **{is_mean:.2f}**"
             + (" - generate more to make this meaningful; a single image always gives 1.00" if len(imgs) < 2 else "")]
    b = BENCH.get(MODELS[model_name]["config"])
    if b:
        lines.append(f"Milestone 3 benchmark for this model ({int(b['N'])} COCO captions): CLIP {b['CLIP_mean']:.4f}, "
                     f"IS {b['IS_mean']:.2f} ± {b['IS_std']:.2f}, FID {b['FID']:.1f}. IS from a few images runs far "
                     "lower than from 500, so compare CLIP per image and IS only loosely.")
    return img, "\n\n".join(lines), history


def compare_all(prompt, seed):
    # every model, same prompt and seed; the SD family (GPU 0) and LDM/aMUSEd (GPU 1) run in parallel threads
    if not (prompt or "").strip():
        raise gr.Error("Type a prompt first.")

    def run(names):
        out = {}
        for n in names:
            t = time.perf_counter()
            out[n] = (generate(prompt, n, seed).convert("RGB"), time.perf_counter() - t)
        return out

    sd_family = [n for n, c in MODELS.items() if c["kind"] in ("sd", "adapter")]
    rest = [n for n in MODELS if n not in sd_family]
    if OTHER_DEVICE != DEVICE:
        with ThreadPoolExecutor(2) as ex:
            a, b = ex.submit(run, sd_family), ex.submit(run, rest)
            done = {**a.result(), **b.result()}
    else:
        done = run(list(MODELS))
    return [(done[n][0], f"{n} · CLIP {clip_score(done[n][0], prompt):.3f} · {done[n][1]:.1f} s") for n in MODELS]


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
                prompt = gr.Textbox(label="Prompt", value="a dog sitting on a couch next to a window",
                                    info=f"Limit: {MAX_TOKENS} tokens; longer prompts are cut off")
                limit = gr.Markdown()
                model = gr.Dropdown(list(MODELS), value=list(MODELS)[1], label="Model")
                seed = gr.Number(value=42, precision=0, label="Seed (same seed = same starting noise)")
                go = gr.Button("Generate", variant="primary")
            with gr.Column():
                out = gr.Image(label="Result")
                scores = gr.Markdown()
        history = gr.State({})  # per browser session: model name -> its generated images, for Inception Score
        go.click(generate_and_score, [prompt, model, seed, history], [out, scores, history])
        for c in (prompt, model):
            c.change(token_info, [prompt, model], limit)
        demo.load(token_info, [prompt, model], limit)
    with gr.Tab("Compare all models"):
        gr.Markdown(f"Every model on one prompt and seed. GPUs: **{N_GPU}**"
                    + (" - SD family on cuda:0, LDM/aMUSEd on cuda:1, in parallel." if OTHER_DEVICE != DEVICE else "."))
        with gr.Row():
            c_prompt = gr.Textbox(label="Prompt", value="a dog sitting on a couch next to a window", scale=4)
            c_seed = gr.Number(value=42, precision=0, label="Seed", scale=1)
        c_go = gr.Button("Generate with all models", variant="primary")
        c_gal = gr.Gallery(label="Results (CLIP score vs. prompt, seconds per image)", columns=4, height=640)
        c_go.click(compare_all, [c_prompt, c_seed], c_gal)
    with gr.Tab("Saved renders (milestone 3)", visible=bool(GALLERY)):
        idx = gr.Slider(0, 499, value=0, step=1, label="Caption index")
        which = gr.CheckboxGroup(list(GALLERY), value=list(GALLERY)[:5], label="Configs")
        cap, gal = gr.Textbox(label="Caption", interactive=False), gr.Gallery(columns=4, height=520)
        for c in (idx, which):
            c.change(show_saved, [idx, which], [cap, gal])
        demo.load(show_saved, [idx, which], [cap, gal])

if __name__ == "__main__":
    if os.environ.get("PRELOAD", "1") == "1":
        preload()
    demo.launch(share=ON_KAGGLE)  # Kaggle opens no ports, so it needs the public gradio.live tunnel
