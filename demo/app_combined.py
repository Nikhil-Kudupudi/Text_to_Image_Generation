"""Text to Image Generation: one prompt, every model side by side, with CLIP, FID and IS per model.

Copy of app.py with a single compare-all page in a dark three-colour theme.
Run from anywhere:  python demo/app_combined.py
On Kaggle: paste this file into one cell of a GPU (T4) notebook with Internet on, attach a dataset
holding outputs/milestone_3/ (at least adapter/*.pt), run the cell, open the printed gradio.live link.
Delete the whole demo/ folder to remove it; nothing else in the repo depends on it.
Settings below are copied from the milestone 3 notebooks.
"""
import os
import random
import re
import subprocess
import sys
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ON_KAGGLE = Path("/kaggle/input").is_dir()
if ON_KAGGLE:  # Kaggle's image lacks these; locally uv installs them
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "gradio"], check=True)

import gradio as gr
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from diffusers import (AmusedPipeline, EulerAncestralDiscreteScheduler, LDMTextToImagePipeline,
                       PNDMScheduler, StableDiffusionPipeline)
from torchmetrics.functional.multimodal.clip_score import _clip_score_update
from torchmetrics.multimodal.clip_score import CLIPScore
from transformers import AutoModel, AutoTokenizer, CLIPTokenizer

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


# ---- scores ----
_judge = {}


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
        _judge["clip"] = clip
    return _judge["clip"]


BENCH = {}
if (M3 / "tables" / "m3_metrics.csv").is_file():
    BENCH = pd.read_csv(M3 / "tables" / "m3_metrics.csv").query("group == 'models'").set_index("config").to_dict("index")


@torch.no_grad()
def clip_score(img, prompt):
    clip = get_judge()
    native = torch.from_numpy(np.array(img)).permute(2, 0, 1)
    score, _ = _clip_score_update([native], [prompt.strip()], clip.model, clip.processor)
    return float(score) / 100


def run_all(prompt, seed):
    # every model, same prompt and seed; the SD family (GPU 0) and LDM/aMUSEd (GPU 1) run in parallel threads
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
            return {**a.result(), **b.result()}
    return run(list(MODELS))


# ---- UI: three colours (ink background, slate surface, amber accent) plus white/grey text ----
INK, SLATE, AMBER = "#0B0F19", "#161C2C", "#F5B041"
TEXT, MUTED, LINE = "#E8EAF0", "#8A91A6", "#262E44"

_v = dict(body_background_fill=INK, background_fill_primary=INK, background_fill_secondary=SLATE,
          block_background_fill=SLATE, block_border_color=LINE, border_color_primary=LINE,
          block_label_background_fill=SLATE, block_label_text_color=MUTED, block_title_text_color=TEXT,
          body_text_color=TEXT, body_text_color_subdued=MUTED, input_background_fill=INK,
          input_border_color=LINE, input_border_color_focus=AMBER, button_primary_background_fill=AMBER,
          button_primary_background_fill_hover="#FFC864", button_primary_text_color=INK,
          button_primary_border_color=AMBER, button_secondary_background_fill=SLATE,
          button_secondary_text_color=AMBER, button_secondary_border_color=AMBER, color_accent_soft=SLATE)
# same values for light and dark mode, so the page is dark whatever the browser prefers
THEME = gr.themes.Base(font=[gr.themes.GoogleFont("Inter"), "system-ui", "sans-serif"]).set(
    **_v, **{k + "_dark": v for k, v in _v.items()})

CSS = f"""
.gradio-container {{max-width: 1320px !important; margin: 0 auto;}}
#hero h1 {{font-size: 2.4rem; font-weight: 700; margin: 8px 0 4px; color: {TEXT};}}
#hero h1 span {{color: {AMBER};}}
#hero p {{color: {MUTED}; margin: 0 0 6px;}}
#fixes p {{color: {MUTED}; font-size: .85rem; margin: 0;}}
.card {{background: {SLATE}; border: 1px solid {LINE}; border-radius: 14px; padding: 10px !important;}}
.meta .name {{font-weight: 600; color: {TEXT}; font-size: .95rem;}}
.meta .stats {{display: flex; gap: 18px; margin: 6px 0 2px;}}
.meta .stats div {{display: flex; flex-direction: column;}}
.meta .v {{font-size: 1.35rem; font-weight: 700; color: {AMBER}; font-variant-numeric: tabular-nums;}}
.meta .k {{font-size: .72rem; color: {MUTED}; text-transform: uppercase; letter-spacing: .06em;}}
.meta .note {{font-size: .72rem; color: {MUTED};}}
"""


# ---- suggested prompts: the 500 held-out COCO captions from milestone 3 ----
_csv = M3 / "tables" / "m3_prompts.csv"
PROMPTS = pd.read_csv(_csv)["caption"].str.strip().str.lower().tolist() if _csv.is_file() else [
    "a dog sitting on a couch next to a window", "a red double decker bus driving down a city street",
    "a plate of food with broccoli and rice", "a man riding a wave on top of a surfboard",
    "two giraffes standing next to each other in a field"]


# ---- prompt cleaning: lowercase, single spaces, spelling fixed against a bag of words ----
# bag = COCO caption words (counts) + CLIP's whole-word vocabulary (lower id = more frequent)
COCO = Counter(re.findall(r"[a-z]+", " ".join(PROMPTS)))
_rank = {}


def rank():
    if not _rank:
        vocab = CLIPTokenizer.from_pretrained(CLIP_REPO).get_vocab()
        _rank.update({k[:-4]: i for k, i in vocab.items()
                      if k.endswith("</w>") and k[:-4].isascii() and k[:-4].isalpha() and k[:-4].islower()})
    return _rank


def edits1(w):
    s = [(w[:i], w[i:]) for i in range(len(w) + 1)]
    abc = "abcdefghijklmnopqrstuvwxyz"
    return ({a + b[1:] for a, b in s if b} | {a + b[1] + b[0] + b[2:] for a, b in s if len(b) > 1}
            | {a + c + b[1:] for a, b in s if b for c in abc} | {a + c + b for a, b in s for c in abc})


def correct(w):
    r = rank()
    commonest = lambda c: (COCO[c], -r.get(c, 10 ** 9))  # noqa: E731
    if len(w) < 3 or w in COCO:
        return w
    if w in r:
        # CLIP's vocab holds some web typos (teh, thier, adn): fix a word whose letter swap is 10x more frequent
        swaps = [x for x in (w[:i] + w[i + 1] + w[i] + w[i + 2:] for i in range(len(w) - 1))
                 if r.get(x, 10 ** 9) * 10 < r[w]]
        return max(swaps, key=commonest) if swaps else w
    for cands in (edits1(w), None):
        cands = cands if cands is not None else {e2 for e1 in edits1(w) for e2 in edits1(e1)}
        known = [c for c in cands if c in COCO or c in r]
        if known:
            return max(known, key=commonest)
    return w  # shortcut: unknown words with no match within 2 edits stay as typed (names, rare words)


def clean(prompt):
    text = " ".join((prompt or "").lower().split())
    fixes = []

    def fix(m):
        new = correct(m.group())
        if new != m.group():
            fixes.append(f"{m.group()} → {new}")
        return new
    return re.sub(r"[a-z]+", fix, text), fixes


def card_html(name, clip=None, sec=None):
    b = BENCH.get(MODELS[name]["config"])
    stat = lambda v, k: f'<div><span class="v">{v}</span><span class="k">{k}</span></div>'  # noqa: E731
    return (f'<div class="meta"><div class="name">{name}</div><div class="stats">'
            + stat(f"{clip:.3f}" if clip is not None else "–", "CLIP")
            + stat(f'{b["FID"]:.1f}' if b else "–", "FID") + stat(f'{b["IS_mean"]:.2f}' if b else "–", "IS")
            + stat(f"{sec:.1f} s" if sec is not None else "–", "time")
            + '</div><div class="note">CLIP: this image vs. the prompt. Time: to generate this image. FID, IS: this '
              'model over 500 COCO captions (both describe a set of images, so a single image has none).</div></div>')


def compare(prompt, seed):
    text, fixes = clean(prompt)
    if not text:
        raise gr.Error("Type a prompt first.")
    done = run_all(text, seed)
    out = [text, "Corrected: " + ", ".join(fixes) if fixes else ""]
    for n in MODELS:
        img, sec = done[n]
        out += [img, card_html(n, clip_score(img, text), sec)]
    return out


where = ("SD family on cuda:0 and LDM / aMUSEd on cuda:1, in parallel" if OTHER_DEVICE != DEVICE
         else f"all on {DEVICE.type}")

with gr.Blocks(title="Text to Image Generation") as demo:
    gr.HTML(f'<div id="hero"><h1>Text to Image <span>Generation</span></h1>'
            f'<p>One prompt, {len(MODELS)} models, the same seed ({N_GPU} GPU: {where}).</p></div>')
    with gr.Row(equal_height=True):
        prompt = gr.Textbox(label="Prompt", value=PROMPTS[0], scale=6,
                            info=f"Lowercased, extra spaces removed and spelling fixed before generating. "
                                 f"Each model reads at most {MAX_TOKENS} tokens")
        seed = gr.Number(value=42, precision=0, label="Seed", scale=1)
    with gr.Row():
        suggest = gr.Button("Suggest a prompt", variant="secondary")
        go = gr.Button("Generate with all models", variant="primary")
    fixes = gr.Markdown(elem_id="fixes")
    outputs, names = [], list(MODELS)
    for i in range(0, len(names), 4):
        with gr.Row(equal_height=True):
            for n in names[i:i + 4]:
                with gr.Column(elem_classes="card", min_width=240):
                    outputs.append(gr.Image(show_label=False, height=280, interactive=False))
                    outputs.append(gr.HTML(card_html(n)))
    suggest.click(lambda: random.choice(PROMPTS), None, prompt)
    go.click(compare, [prompt, seed], [prompt, fixes] + outputs)

if __name__ == "__main__":
    if os.environ.get("PRELOAD", "1") == "1":
        preload()
    # Kaggle opens no ports, so it needs the public gradio.live tunnel
    demo.launch(share=ON_KAGGLE, theme=THEME, css=CSS)
