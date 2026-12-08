"""Packs results the project already produced into explainer/data.js and explainer/assets/.

Loads no model and generates nothing: it reads the CSV/JSON tables, the stored milestone-1 embeddings
(.npy) and copies existing rendered images as small JPEGs. Run from the repo root:
    python explainer/build_assets.py
"""
import csv
import json
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "explainer" / "assets"
GALLERY_IDX = [39, 2, 6, 23, 26, 48, 51, 9]
M3_CONFIGS = ["sd_baseline", "sd_tuned", "sd_tuned_clipskip2", "ldm_bert", "amused", "sd_bert_adapter", "sd_gpt2_adapter"]
SWEEP = ["sweep_g1", "sweep_g3", "sweep_g5", "sweep_g7.5", "sweep_g11", "sweep_g15"]


def jpg(src, dst, size=256):
    if not dst.exists():
        dst.parent.mkdir(parents=True, exist_ok=True)
        Image.open(src).convert("RGB").resize((size, size), Image.Resampling.LANCZOS).save(dst, quality=82)
    return "assets/" + dst.relative_to(OUT).as_posix()


def rd_csv(p):
    return list(csv.DictReader(open(p, encoding="utf-8")))


def rd_json(p):
    return json.load(open(p, encoding="utf-8"))


T = ROOT / "outputs" / "tables"
S = ROOT / "outputs" / "milestone_2_sd1.5" / "outputs"
R3 = ROOT / "results" / "milestone_3" / "tables"
data = {
    "m1": {k: rd_json(T / f"{k}.json") for k in
           ["caption_filter_stages", "caption_token_stats", "cleaning_rule_hits", "clip_retrieval_metrics",
            "embedding_health", "encoder_sibling_scores", "raw_caption_stats", "subset_summary", "generation_runs"]},
    "m2": {
        "sd15": rd_json(S / "tables" / "milestone_2_sd15.json"),
        "samplers": rd_csv(S / "sweep" / "sampler_results.csv"),
        "guidance": rd_csv(S / "sweep" / "guidance_results.csv"),
        "schedule": rd_csv(S / "sweep" / "schedule_results.csv"),
        "encoders": rd_json(ROOT / "outputs" / "encoders_outputs" / "outputs" / "tables" / "milestone_2_encoders.json"),
        "comparison": rd_json(ROOT / "outputs" / "milestone_2_comparision_outputs" / "outputs" / "tables" / "milestone_2_comparison.json"),
    },
    "m3": {
        "metrics": rd_csv(R3 / "m3_metrics.csv"),
        "ranking": rd_csv(R3 / "m3_ranking.csv"),
        "gen_log": rd_csv(R3 / "m3_generation_log.csv") + rd_csv(R3 / "m3_sweep_log.csv"),
        "bert_adapter": rd_json(R3 / "m3_bert_adapter_train.json"),
        "gpt2_adapter": rd_json(R3 / "m3_gpt2_adapter_train.json"),
    },
}

# same caption across every milestone-3 config, plus the real COCO photo
prompts = {int(p["idx"]): p for p in rd_csv(R3 / "m3_prompts.csv")}
clip = {(c["config"], int(c["idx"])): float(c["clip"]) for c in rd_csv(R3 / "m3_clip_per_image.csv")}
IMG = ROOT / "outputs" / "milestone_3" / "images"
data["gallery"] = []
for i in GALLERY_IDX:
    p = prompts[i]
    item = {"idx": i, "caption": p["caption"], "seed": 42 + i, "images": {}, "clip": {},
            "real": jpg(ROOT / "data" / "processed" / "images_512" / p["image_512_path"], OUT / "gallery" / f"{i}_real.jpg")}
    for c in M3_CONFIGS + SWEEP:
        item["images"][c] = jpg(IMG / c / f"{i:03d}.png", OUT / "gallery" / f"{i}_{c}.jpg")
        item["clip"][c] = round(clip[(c, i)], 4)
    data["gallery"].append(item)

# per-image CLIP distribution per config (for the histogram)
dist = {}
for (c, _), v in clip.items():
    dist.setdefault(c, []).append(round(v, 3))
data["clip_dist"] = dist

# milestone-2 sweep: the first 4 of the 10 fixed prompts, same latents for every config
data["m2_images"] = {}
for d in sorted(p for p in (S / "sweep").iterdir() if p.is_dir()):
    files = sorted(f for f in d.glob("*.png") if f.name != "grid.png")[:4]
    data["m2_images"][d.name] = [jpg(f, OUT / "m2" / f"{d.name}_{k}.jpg", 192) for k, f in enumerate(files)]

for name in ["m3_bert_adapter_samples", "m3_gpt2_adapter_samples"]:
    dst = OUT / "plots" / f"{name}.jpg"
    if not dst.exists():
        dst.parent.mkdir(parents=True, exist_ok=True)
        Image.open(ROOT / "results" / "milestone_3" / "plots" / f"{name}.png").convert("RGB").save(dst, quality=80)

# stored milestone-1/2 embeddings: real numbers for one caption, its sibling and a random caption
pairs = rd_csv(ROOT / "data" / "processed" / "pairs.csv")
demo_img = prompts[39]["image_id"]
a, b = [int(r["pair_idx"]) for r in pairs if r["image_id"] == demo_img][:2]
c = 300
E = ROOT / "data" / "processed" / "embeddings"
G = ROOT / "outputs" / "encoders_outputs" / "outputs" / "embeddings"
enc = {"CLIP SD pooled (ViT-L/14)": E / "clip_sd_pooled.npy", "CLIP joint (ViT-B/32)": E / "clip_text_joint.npy",
       "BERT mean": E / "bert_mean.npy", "BERT [CLS]": E / "bert_cls.npy", "GPT-2 mean": G / "gpt2_mean.npy"}
vecs = {}
for name, path in enc.items():
    m = np.load(path)
    u = m[[a, b, c]].astype(np.float64)
    cs = lambda x, y: float(x @ y / np.linalg.norm(x) / np.linalg.norm(y))
    vecs[name] = {"dim": int(m.shape[1]), "first": [np.round(u[k, :48], 3).tolist() for k in range(3)],
                  "sibling_cos": round(cs(u[0], u[1]), 4), "random_cos": round(cs(u[0], u[2]), 4)}
data["embeds"] = {"captions": [pairs[a]["caption"], pairs[b]["caption"], pairs[c]["caption"]], "encoders": vecs}

(ROOT / "explainer" / "data.js").write_text("window.DATA = " + json.dumps(data, separators=(",", ":")) + ";\n", encoding="utf-8")
print("data.js", (ROOT / "explainer" / "data.js").stat().st_size // 1024, "KB")
