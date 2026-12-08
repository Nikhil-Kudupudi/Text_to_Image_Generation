# Text-to-Image Generation — standalone notebooks

Generating images from text with Transformer text encoders and diffusion models, on COCO 2017
captions.

IE 7615 Deep Learning for AI, Northeastern University — Hemanth Rajaboyina, Jaya Raghu Ram
Penugonda, Nikhil Kudupudi, Sri Lakshmi Swetha Jalluri.

**Final report** (IEEE format): [`docs/final_report.pdf`](docs/final_report.pdf)
([`.docx`](docs/final_report.docx)).

**This branch is the Kaggle/Colab upload.** Each notebook is self-contained: there is no `src/`
package, nothing to clone, nothing to install in editable mode. Upload a single `.ipynb` and run it.

For the normal repository layout — `src/modules/`, the test suite, the implementation plan — see the
`feat-milestone-2` branch.

## The notebooks

| Notebook | What it produces | Needs |
|---|---|---|
| `notebooks/combined_milestone_1.ipynb` | the curated subset, CLIP + BERT embeddings, sanity checks | COCO val2017 + annotations |
| `notebooks/milestone_2_sd15.ipynb` | `prompt_embeds` integration, baseline, CFG + sampler + noise-schedule sweep, DDPM illustration | milestone 1's `data/processed/` |
| `notebooks/milestone_2_encoders.ipynb` | CLIP vs BERT vs GPT-2 sibling-gap comparison, no generation | milestone 1's `data/processed/` |
| `notebooks/milestone_2_comparison.ipynb` | SD 1.5 vs aMUSEd vs LDM-BERT — transformer-only against diffusion | the above, plus ~7 GB of weights |
| `notebooks/milestone-3-render-models.ipynb` | 500 images each for SD baseline, SD tuned, SD tuned + CLIP penultimate layer, LDM-BERT, aMUSEd (~3.5 h on a T4) | milestone 1's `data/processed/` |
| `notebooks/milestone-3-render-guidance.ipynb` | 200 images each for the tuned SD setting at guidance 1, 3, 5, 7.5, 11, 15 (~2.5 h on a T4) | milestone 1's `data/processed/` |
| `notebooks/milestone-3-train-bert-adapter.ipynb` | trains a BERT → CLIP-space adapter for SD 1.5 (UNet, VAE, BERT frozen), then renders the 500 evaluation captions as `sd_bert_adapter` (~1.7 h on a T4) | milestone 1's `data/processed/` |
| `notebooks/milestone-3-train-gpt2-adapter.ipynb` | the same for GPT-2, rendered as `sd_gpt2_adapter` (~1.9 h on a T4) | milestone 1's `data/processed/` |
| `notebooks/milestone_3_evaluation.ipynb` | FID, Inception Score, CLIP alignment, guidance and embedding sensitivity, comparison plots and ranking (~1 h); generates nothing | `data/processed/` plus the outputs of the render and adapter notebooks |

Each notebook's run log is in [`logs/`](logs/).

### Milestone 3 run order

The render and adapter notebooks are independent; run them first, in any order (parallel Kaggle
sessions if you like). Then create the evaluation notebook and **Add Input → Your Work → Notebook
output** for each of them, alongside the `coco-processed` Dataset. The evaluation notebook finds the
rendered `images/` and `tables/` folders wherever Kaggle mounts them, and skips any config folder
that is missing, so a partly finished render can still be scored.

## Where it was run

Most of the work — model configuration, the settings sweep, adapter training, rendering, and the FID
runs — was done on **Kaggle** with a **Tesla T4 (16 GB)** GPU, inside Kaggle's **30 GPU-hours per
week** limit. That limit is why rendering is split across several notebooks that each fit in one
session.

Anything that could be evaluated from already-rendered outputs was run **locally** instead (RTX 5060
Laptop GPU, 8 GB — see [Hardware](#hardware)). The final `milestone_3_evaluation.ipynb` run, which
produced the metrics and plots in `results/`, is one of these: it read the downloaded Kaggle renders
from `outputs/milestone_3/`.

## Results

Final milestone 3 results live in [`results/milestone_3/`](results/milestone_3/).

**Tables** — [`results/milestone_3/tables/`](results/milestone_3/tables/)

| File | Contents |
|---|---|
| [`m3_metrics.csv`](results/milestone_3/tables/m3_metrics.csv) / [`.json`](results/milestone_3/tables/m3_metrics.json) | FID, IS, CLIP score and time per image for every config |
| [`m3_ranking.csv`](results/milestone_3/tables/m3_ranking.csv) | per-question ranking (models, guidance, embedding) by FID, IS and CLIP |
| [`m3_clip_per_image.csv`](results/milestone_3/tables/m3_clip_per_image.csv) | CLIP score for every generated image |
| [`m3_prompts.csv`](results/milestone_3/tables/m3_prompts.csv), [`m3_prompts_guidance.csv`](results/milestone_3/tables/m3_prompts_guidance.csv) | the 500 / 200 evaluation captions |
| [`m3_generation_log.csv`](results/milestone_3/tables/m3_generation_log.csv), [`m3_sweep_log.csv`](results/milestone_3/tables/m3_sweep_log.csv) | per-image render logs for the model and guidance runs |
| [`m3_bert_adapter_log.csv`](results/milestone_3/tables/m3_bert_adapter_log.csv), [`m3_gpt2_adapter_log.csv`](results/milestone_3/tables/m3_gpt2_adapter_log.csv) | adapter training loss per step |
| [`m3_bert_adapter_train.json`](results/milestone_3/tables/m3_bert_adapter_train.json), [`m3_gpt2_adapter_train.json`](results/milestone_3/tables/m3_gpt2_adapter_train.json) | adapter training config and summary |

**Plots** — [`results/milestone_3/plots/`](results/milestone_3/plots/)

| Plot | Shows |
|---|---|
| [`m3_ranking.png`](results/milestone_3/plots/m3_ranking.png) | overall ranking |
| [`m3_fid_is_bars.png`](results/milestone_3/plots/m3_fid_is_bars.png) | FID and IS per config |
| [`m3_clip_alignment.png`](results/milestone_3/plots/m3_clip_alignment.png) | CLIP alignment per config |
| [`m3_quality_vs_alignment.png`](results/milestone_3/plots/m3_quality_vs_alignment.png) | quality against alignment trade-off |
| [`m3_embedding_choice.png`](results/milestone_3/plots/m3_embedding_choice.png) | text-embedding comparison |
| [`m3_guidance_sensitivity.png`](results/milestone_3/plots/m3_guidance_sensitivity.png), [`m3_guidance_grid.png`](results/milestone_3/plots/m3_guidance_grid.png) | guidance-scale sweep |
| [`m3_prompt_grid.png`](results/milestone_3/plots/m3_prompt_grid.png), [`m3_best_worst_alignment.png`](results/milestone_3/plots/m3_best_worst_alignment.png) | sample images; best and worst aligned |
| [`m3_bert_adapter_loss.png`](results/milestone_3/plots/m3_bert_adapter_loss.png), [`m3_gpt2_adapter_loss.png`](results/milestone_3/plots/m3_gpt2_adapter_loss.png) | adapter training loss |
| [`m3_bert_adapter_samples.png`](results/milestone_3/plots/m3_bert_adapter_samples.png), [`m3_gpt2_adapter_samples.png`](results/milestone_3/plots/m3_gpt2_adapter_samples.png) | adapter samples |
| [`m3_render_models_preview.png`](results/milestone_3/plots/m3_render_models_preview.png), [`m3_render_guidance_preview.png`](results/milestone_3/plots/m3_render_guidance_preview.png) | render previews |
| [`m3_render_models_time.png`](results/milestone_3/plots/m3_render_models_time.png), [`m3_render_guidance_time.png`](results/milestone_3/plots/m3_render_guidance_time.png) | render time per image |

Headline (500 captions, guidance 7.5): **SD 1.5 baseline** ranks first (FID 81.0, IS 18.1), **SD
tuned** a close second with the best CLIP score (0.316) at ~40% less time per image. The GPT-2
adapter ranks last (CLIP 0.228).

## How a notebook is self-contained

Plain code cells, top to bottom. No `%%` magics, no files written beside the notebook, nothing
imported from this repository — each notebook defines the handful of functions it needs, where it
needs them.

Where the same idea appears in more than one encoder the functions are named apart
(`encode_clip_text`, `encode_bert_text`, `encode_gpt2_text`), because the encoders notebook uses
all three at once and a single `encode_text` would shadow the other two.

On Kaggle everything written lands under **`/kaggle/working/`** — artefacts in
`/kaggle/working/outputs/` (plots, tables, generated images, the sweep). The Dataset is read **in place** from `/kaggle/input/`: nothing is ever written under it, so there
is no copy. The setup cell searches all of `/kaggle/input` for it, however deeply it is nested, so a
path like `/kaggle/input/datasets/<owner>/<slug>/processed/` is found automatically.

Off Kaggle, paths stay relative to the working directory (`./data/`, `./outputs/`).

## Running on Kaggle

1. **New Notebook → File → Import Notebook**, and pick the `.ipynb` you want.
2. **Settings → Accelerator → GPU** (T4 or P100).
3. For any milestone 2 notebook, attach milestone 1's output as a Dataset — see below.
4. Run all.

The setup cell finds whichever attached Dataset contains `processed/pairs.parquet` and reads it
where it sits. If nothing is attached it stops and names what it did see.

### What to upload as a Dataset

Upload **`data/processed/` only** — about 390 MB. Not `data/val2017/` or `data/annotations/`
(1.6 GB between them); no milestone 2 notebook reads raw COCO.

| Inside `data/processed/` | Size | Needed |
|---|---|---|
| `images_512/` | 323 MB | yes — the real-photo CLIP reference the generated scores are read against |
| `pairs.parquet`, `pairs.csv`, `metadata.json` | 2 MB | yes |
| `embeddings/` | 66 MB | optional; the encoders notebook recomputes them |

To run **milestone 1** on Kaggle instead, do not upload COCO — attach one of the public "COCO 2017"
Datasets already hosted there.

### Internet toggle

Off by default, and enabling it needs phone verification.

- **On** — `from_pretrained` downloads what it needs. Simplest.
- **Off** — attach the Stable Diffusion 1.5 snapshot as a second Dataset and point `HF_HOME` at it.
  `milestone_2_comparison.ipynb` additionally needs aMUSEd and LDM-BERT, roughly 7 GB more.

### On a T4

`BATCH_SIZE` is 4, sized for an 8 GB laptop GPU. A T4 has 16 GB, so edit the settings cell:

```python
BATCH_SIZE = 8
```

which roughly halves the sweep.

## Running on Colab

Upload the notebook and pick a GPU runtime. `/content` is writable, so the setup cell does nothing
special — but Colab has no Datasets, so run `combined_milestone_1.ipynb` first in the same session
(it downloads ~1 GB of COCO) before any milestone 2 notebook.

## Running locally

```bash
uv sync
uv run jupyter lab
```

Artefacts land in `./data/` and `./outputs/` relative to wherever the kernel started.

## Hardware

Measured on an RTX 5060 Laptop GPU (8 GB, `sm_120`): peak **2.62 GB**, about **2.5 s** per 512 px
image at 20 steps, and the full sweep in roughly 12 minutes.

Blackwell cards (RTX 50-series) need CUDA 12.8 or newer; older PyTorch wheels fail with "no kernel
image available". To check:

```bash
python -c "import torch; print(torch.cuda.get_device_capability(0), torch.cuda.get_arch_list())"
```

The capability tuple must appear in the arch list — `(12, 0)` means `sm_120` has to be there.

## Demo app

[`demo/app.py`](demo/app.py) is a small Gradio app: type a prompt, pick a model (SD 1.5 baseline /
tuned / tuned + clip-skip 2, the BERT and GPT-2 adapters, LDM-BERT, aMUSEd), and generate an image.
It also browses the already-rendered milestone 3 images. It is self-contained; nothing else depends
on it.

```bash
uv sync
uv run python demo/app.py
```

- Models download from Hugging Face on first use; a GPU is strongly recommended.
- The adapter options load `bert_to_clip.pt` / `gpt2_to_clip.pt` from `outputs/milestone_3/adapter/`,
  and the gallery reads `outputs/milestone_3/`. These come from the milestone 3 notebooks and are
  not committed to the repo.
- Set `PRELOAD=0` to skip loading SD 1.5 and the adapters at startup.

## Documentation

- [docs/milestone_1.md](docs/milestone_1.md) — project setup and dataset preparation.
- [docs/milestone_1_artifacts.md](docs/milestone_1_artifacts.md) — what milestone 1 leaves on disk.
- [docs/milestone_2.md](docs/milestone_2.md) — conditional generation and tuning: the generation
  arms, the guidance and noise-schedule sweep, and what was excluded.
