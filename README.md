# Text-to-Image Generation — standalone notebooks

Generating images from text with Transformer text encoders and diffusion models, on COCO 2017
captions.

IE 7615 Deep Learning for AI, Northeastern University — Hemanth Rajaboyina, Jaya Raghu Ram
Penugonda, Nikhil Kudupudi, Sri Lakshmi Swetha Jalluri.

**Final report** (IEEE format): [`docs/final_report.pdf`](docs/final_report.pdf)
([`.docx`](docs/final_report.docx)). **Slides:** [`docs/final_presentation.pdf`](docs/final_presentation.pdf)
([`.pptx`](docs/final_presentation.pptx)). **Repository:**
<https://github.com/Nikhil-Kudupudi/Text_to_Image_Generation>. **Trained adapters + score tables (Kaggle):**
<https://www.kaggle.com/datasets/kudupudinikhil/milestone-4-dataset> — attach it to a Kaggle GPU notebook and run [`demo/app_combined.py`](demo/app_combined.py) there
(see [Demo app](#demo-app)).

**This branch is the Kaggle/Colab upload.** Each notebook is self-contained: there is no `src/`
package, nothing to clone, nothing to install in editable mode. Upload a single `.ipynb` and run it.

For the normal repository layout — `src/modules/`, the test suite, the implementation plan — see the
`feat-milestone-2` branch.

## Repository layout

| Folder | What is in it |
|---|---|
| [`notebooks/`](notebooks/) | The 11 notebooks, numbered `01`–`11` in run order (table below) |
| [`logs/`](logs/) | Run log of each notebook, with the same number and name (`01` and `11` have no log file; their outputs are saved in the notebook) |
| [`results/milestone_3/`](results/milestone_3/) | Model comparison (500 captions): score tables and plots |
| [`results/milestone_3_guidance_1000/`](results/milestone_3_guidance_1000/), [`results/milestone_3_guidance_200/`](results/milestone_3_guidance_200/) | Guidance sweeps: score tables, bootstrap intervals, decision, plots |
| [`demo/`](demo/) | Gradio demo: `app.py` (one model at a time), `app_combined.py` (every model side by side) |
| [`demo_results/`](demo_results/) | `app_combined.py` screenshots (`compare_all_umbrella.png`, `compare_all_dogs.jpg`) and each model's image for the dogs prompt (`dogs_per_model/`) |
| [`docs/`](docs/) | Final report and slides (PDF + Office), proposal, milestone write-ups |
| [`explainer/`](explainer/) | Static page explaining milestones 1–3 |

## The notebooks

In the order they were run. Every notebook after milestone 1 reads milestone 1's `data/processed/`
(the `coco-processed` Kaggle Dataset).

| # | Notebook | Purpose | Where it ran | What was observed |
|---|---|---|---|---|
| 1 | [`01_milestone_1_data_prep.ipynb`](notebooks/01_milestone_1_data_prep.ipynb) | Clean COCO 2017 val captions, curate 3,000 images × 2 captions, CLIP and BERT embeddings, sanity checks | Local, RTX 5060 Laptop GPU (8 GB) | 25,014 captions → 24,784 after cleaning and de-duplication → 6,000 pairs; CLIP encoding 15.9 s |
| 2 | [`02_milestone_2_sd15.ipynb`](notebooks/02_milestone_2_sd15.ipynb) | Feed our own `prompt_embeds` into SD 1.5; 22-config sampler / steps / guidance / noise-schedule sweep on 10 captions; DDPM illustration | Kaggle, Tesla T4 ([log](logs/02_milestone_2_sd15.txt)) | Our embeddings match the pipeline's (rel. diff 9.2×10⁻⁴); Euler-ancestral 30 steps best (CLIPScore 0.320 vs 0.302 for the default PNDM 50); guidance was swept on only 10 captions (g 1/4/7.5/11/15: 0.270/0.306/0.302/0.315/0.307), so SD's default 7.5 was kept; DDPM 1,000 steps takes 212 s/image |
| 3 | [`03_milestone_2_encoders.ipynb`](notebooks/03_milestone_2_encoders.ipynb) | Compare CLIP, BERT, GPT-2 caption embeddings (no generation) | Kaggle, Tesla T4 ([log](logs/03_milestone_2_encoders.txt)) | CLIP separates captions of the same image from random pairs best (gap 0.279 vs BERT-mean 0.124, GPT-2 < 0.001) |
| 4 | [`04_milestone_2_comparison.ipynb`](notebooks/04_milestone_2_comparison.ipynb) | SD 1.5 vs aMUSEd vs LDM-BERT on 10 shared captions | Kaggle, Tesla T4 ([log](logs/04_milestone_2_comparison.txt)) | CLIPScore SD 1.5 0.321, aMUSEd 0.308, LDM-BERT 0.300 (real photos 0.309) |
| 5 | [`05_milestone_3_render_models.ipynb`](notebooks/05_milestone_3_render_models.ipynb) | Render 500 held-out captions with SD baseline, SD tuned, tuned + CLIP penultimate layer, LDM-BERT, aMUSEd (all at g = 7.5) | Kaggle, Tesla T4 ([log](logs/05_milestone_3_render_models.txt)) | 170.0 min; 7.60 / 4.61 / 4.61 / 1.93 / 1.65 s per image; peak 2.63 GB (3.41 GB LDM-BERT) |
| 6 | [`06_milestone_3_render_guidance_200.ipynb`](notebooks/06_milestone_3_render_guidance_200.ipynb) | First guidance sweep: tuned SD on the first 200 captions at g = 1, 3, 5, 7.5, 11, 15 | Kaggle, Tesla T4 ([log](logs/06_milestone_3_render_guidance_200.txt)) | 75.2 min; superseded by the 1,000-caption run: at N = 200 FID was 131–156 and 5 vs 7.5 was a tie |
| 7 | [`07_milestone_3_train_bert_adapter.ipynb`](notebooks/07_milestone_3_train_bert_adapter.ipynb) | Train a 15.4 M-parameter BERT → CLIP-space adapter through SD's denoising loss (UNet, VAE, BERT frozen), render the 500 captions | Kaggle, Tesla T4 ([log](logs/07_milestone_3_train_bert_adapter.txt)) | 53.9 min training + 37.1 min rendering; FID 84.0 (on par with CLIP) but CLIPScore 0.276; closes 69% of the denoising-loss gap |
| 8 | [`08_milestone_3_train_gpt2_adapter.ipynb`](notebooks/08_milestone_3_train_gpt2_adapter.ipynb) | The same for GPT-2 | Kaggle, Tesla T4 ([log](logs/08_milestone_3_train_gpt2_adapter.txt)) | 58.6 + 40.7 min; FID 95.8, CLIPScore 0.228 (last); closes 35% of the gap |
| 9 | [`09_milestone_3_evaluation.ipynb`](notebooks/09_milestone_3_evaluation.ipynb) | FID, IS, CLIPScore for all milestone 3 images, plots, ranking; generates nothing | Local, RTX 5060 ([log](logs/09_milestone_3_evaluation.txt)) | SD baseline best FID / IS at g = 7.5 (81.0, 18.1); SD tuned best CLIPScore (0.316) at 39% less time per image |
| 10 | [`10_milestone_3_render_guidance_1000.ipynb`](notebooks/10_milestone_3_render_guidance_1000.ipynb) | Guidance follow-up: tuned SD on 1,000 captions at g = 1, 2, 5, 7.5, 11, 15, same noise per caption at every g | Kaggle, Tesla T4, one ~7.8 h session ([log](logs/10_milestone_3_render_guidance_1000.txt)) | 6,000 images in 466.7 min; 5.04 s/image (2.79 s at g = 1); peak 2.62 GB |
| 11 | [`11_milestone_3_guidance_evaluation.ipynb`](notebooks/11_milestone_3_guidance_evaluation.ipynb) | FID / IS / CLIPScore per g, paired bootstrap against 7.5, fixed decision rule | Local, RTX 5060 (~6.5 min logged; outputs saved in the notebook) | g = 5 chosen: FID 53.4 vs 56.7 at 7.5 (Δ −3.4, 95% CI [−4.2, −2.3]) at a CLIPScore cost of −0.0012; single images at 7.5 often look sharper |
| 12 | [`demo/app.py`](demo/app.py), [`demo/app_combined.py`](demo/app_combined.py) (scripts) | Gradio demo: one model at a time / every model side by side | Local GPU, or Kaggle T4 (public share link) | SD 1.5 and the adapters use g = 5; LDM-BERT and aMUSEd keep 7.5 |

Each notebook's run log is in [`logs/`](logs/); the 1,000-caption render's log is
[`logs/10_milestone_3_render_guidance_1000.txt`](logs/10_milestone_3_render_guidance_1000.txt).

### Milestone 3 run order

The render and adapter notebooks are independent; run them first, in any order (parallel Kaggle
sessions if you like). Then create the evaluation notebook and **Add Input → Your Work → Notebook
output** for each of them, alongside the `coco-processed` Dataset. The evaluation notebook finds the
rendered `images/` and `tables/` folders wherever Kaggle mounts them, and skips any config folder
that is missing, so a partly finished render can still be scored.

Guidance follow-up: run `10_milestone_3_render_guidance_1000.ipynb` on Kaggle (one session, ~7.8 h on a
T4), download its `outputs/`, then run `11_milestone_3_guidance_evaluation.ipynb` locally with
`M3_RENDER_ROOT` pointing at the downloaded folder (default `outputs/milestone_3_guidance`), or on
Kaggle with the render output attached as an input. `M3_SMOKE=1` does a quick 8-caption check.

## Where it was run

Most of the work — model configuration, the settings sweep, adapter training, rendering, and the FID
runs — was done on **Kaggle** with a **Tesla T4 (16 GB)** GPU, inside Kaggle's **30 GPU-hours per
week** limit. That limit is why rendering is split across several notebooks that each fit in one
session.

Anything that could be evaluated from already-rendered outputs was run **locally** instead (RTX 5060
Laptop GPU, 8 GB — see [Hardware](#hardware)). The final `09_milestone_3_evaluation.ipynb` run, which
produced the metrics and plots in `results/`, is one of these: it read the downloaded Kaggle renders
from `outputs/milestone_3/`. The 1,000-caption guidance render also ran on Kaggle (one ~7.8 h T4
session); its evaluation ran locally on the RTX 5060.

## Results

### Model comparison (500 held-out captions, guidance 7.5 unless stated)

| Model | FID ↓ | IS ↑ | CLIPScore ↑ | s / image |
|---|---|---|---|---|
| SD 1.5 baseline (PNDM, 50 steps) | 81.0 | **18.07 ± 1.70** | 0.312 | 7.60 |
| SD 1.5 tuned (Euler-a, 30 steps) | 83.9 | 16.66 ± 1.67 | **0.316** | 4.61 |
| SD 1.5 tuned, **g = 5** | **80.7** | 16.26 ± 1.64 | 0.315 | — |
| Tuned, CLIP penultimate layer | 84.4 | 16.02 ± 1.44 | 0.309 | 4.61 |
| Tuned, BERT + trained adapter | 84.0 | 13.61 ± 1.26 | 0.276 | 4.45 |
| Tuned, GPT-2 + trained adapter | 95.8 | 10.08 ± 1.29 | 0.228 | 4.88 |
| LDM-BERT (DDIM 50, 256 px) | 101.1 | 13.71 ± 1.21 | 0.303 | 1.93 |
| aMUSEd (12 steps, 256 px) | 106.2 | 11.18 ± 1.08 | 0.304 | 1.65 |
| Real COCO photos | — | 16.90 ± 0.98 | 0.306 | — |

At guidance 7.5 SD 1.5 baseline is the most realistic; SD tuned has the best prompt alignment at 39% less time per
image, and at g = 5 (the first 500 captions of the guidance sweep, same captions and seeds; not timed separately,
[scores](results/milestone_3_guidance_1000/tables/table1_tuned_g5_vs_g7.5_n500.json)) it matches the baseline on FID (80.7 vs 81.0); CLIP is hard to replace (the BERT and GPT-2 adapters lose alignment).

### Guidance follow-up (1,000 captions, tuned SD 1.5)

Guidance 7.5 was SD 1.5's default, kept in milestone 2 without a proper sweep. To check it, the tuned
setting rendered 1,000 captions at six guidance values, each caption starting from the same noise at
every value, and every value was compared with 7.5 by a paired bootstrap over captions.

| g | FID ↓ | ΔFID vs 7.5 [95% CI] | IS ↑ | CLIPScore ↑ | ΔCLIP vs 7.5 [95% CI] |
|---|---|---|---|---|---|
| 1 | 71.4 | +14.7 [+14.8, +19.6]\* | 14.57 | 0.269 | −0.0474 [−0.0500, −0.0450] |
| 2 | **51.3** | −5.5 [−5.9, −2.1] | 20.88 | 0.302 | −0.0140 [−0.0157, −0.0124] |
| **5** | 53.4 | **−3.4 [−4.2, −2.3]** | **21.96** | 0.315 | −0.0012 [−0.0023, −0.0001] |
| 7.5 | 56.7 | 0 | 21.84 | 0.316 | 0 |
| 11 | 59.4 | +2.7 [+1.5, +3.8] | 21.17 | 0.316 | −0.0001 [−0.0011, +0.0010] |
| 15 (rescale 0.7) | 59.3 | +2.5 [+1.2, +4.1] | 21.02 | 0.316 | +0.0001 [−0.0011, +0.0013] |

\* FID intervals come from 50 bootstrap draws and resampling inflates FID, so an interval can sit just
off its point estimate, as for g = 1.

**5 and 7.5 are close.** Caption alignment stops improving at g ≈ 5, while FID rises above g = 2
(51.3 at g = 2 to about 59 at g = 11 and 15). Over all 1,000 images g = 5 has a significantly lower FID than 7.5 (53.4 vs 56.7) at a
negligible CLIPScore cost and the highest IS, so the notebook's fixed decision rule picks g = 5. In
single images 7.5 often looks sharper and more detailed (the kite and bird rows below), but that varies
by prompt. Part of that is because 7.5 is the default SD 1.5 was released and showcased with (guidance
is applied only at sampling; training just drops the caption 10% of the time). Judged over many images,
Euler-a with g = 5 is the better operating point, and we expect that to hold as the evaluation set
grows. The model comparison above stands, because every model was rendered at the same g = 7.5.
At N = 200 the same 5-vs-7.5 comparison was a tie (ΔFID −2.1 [−4.7, +1.6]) and every FID was
inflated (131–156 vs 51–71 at N = 1,000): FID needs large samples.

![Guidance metrics and paired differences from 7.5](results/milestone_3_guidance_1000/plots/guidance_choice.png)

![The same caption and noise across guidance values](results/milestone_3_guidance_1000/plots/guidance_examples.png)

Guidance files — [`results/milestone_3_guidance_1000/tables/`](results/milestone_3_guidance_1000/tables/):
[`guidance_metrics.csv`](results/milestone_3_guidance_1000/tables/guidance_metrics.csv) (metrics and
paired intervals), [`guidance_decision.json`](results/milestone_3_guidance_1000/tables/guidance_decision.json)
(rule inputs and choice), [`guidance_clip_per_image.csv`](results/milestone_3_guidance_1000/tables/guidance_clip_per_image.csv),
[`guidance_fid_bootstrap.csv`](results/milestone_3_guidance_1000/tables/guidance_fid_bootstrap.csv),
[`m3_prompts_guidance_1000.csv`](results/milestone_3_guidance_1000/tables/m3_prompts_guidance_1000.csv)
(the 1,000 captions), [`m3_sweep_log.csv`](results/milestone_3_guidance_1000/tables/m3_sweep_log.csv)
(render cost). The N = 200 comparison is in [`results/milestone_3_guidance_200/`](results/milestone_3_guidance_200/tables/).

### Milestone 3 files

Final milestone 3 results live in [`results/milestone_3/`](results/milestone_3/).

**Tables** — [`results/milestone_3/tables/`](results/milestone_3/tables/)

| File | Contents |
|---|---|
| [`m3_metrics.csv`](results/milestone_3/tables/m3_metrics.csv) / [`.json`](results/milestone_3/tables/m3_metrics.json) | FID, IS, CLIP score and time per image for every config |
| [`m3_ranking.csv`](results/milestone_3/tables/m3_ranking.csv) | per-question ranking (models, guidance, embedding) by FID, IS and CLIP |
| [`m3_clip_per_image.csv`](results/milestone_3/tables/m3_clip_per_image.csv) | CLIP score for every generated image |
| [`m3_prompts.csv`](results/milestone_3/tables/m3_prompts.csv), [`m3_prompts_guidance.csv`](results/milestone_3/tables/m3_prompts_guidance.csv) | the 500 / 200 evaluation captions (model comparison / first guidance sweep) |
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
  `04_milestone_2_comparison.ipynb` additionally needs aMUSEd and LDM-BERT, roughly 7 GB more.

### On a T4

`BATCH_SIZE` is 4, sized for an 8 GB laptop GPU. A T4 has 16 GB, so edit the settings cell:

```python
BATCH_SIZE = 8
```

which roughly halves the sweep.

## Running on Colab

Upload the notebook and pick a GPU runtime. `/content` is writable, so the setup cell does nothing
special — but Colab has no Datasets, so run `01_milestone_1_data_prep.ipynb` first in the same session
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
- [`demo/app_combined.py`](demo/app_combined.py) runs one prompt through every model side by side.
- **Run it on Kaggle to avoid overloading a local GPU's VRAM.** Holding every model at once needs a
  16 GB card (an 8 GB laptop GPU has to swap LDM-BERT and aMUSEd in and out). The trained adapters (`milestone_3/adapter/bert_to_clip.pt`, `gpt2_to_clip.pt`) and the milestone 3
  score tables (`milestone_3/tables/`) are uploaded as the Kaggle dataset
  [kudupudinikhil/milestone-4-dataset](https://www.kaggle.com/datasets/kudupudinikhil/milestone-4-dataset). In a Kaggle notebook with GPU T4 × 2 and
  Internet on, attach that dataset, paste `demo/app_combined.py` into one cell and run it: it installs
  Gradio, finds the adapters under `/kaggle/input/`, puts SD 1.5 + adapters on GPU 0 and LDM-BERT +
  aMUSEd on GPU 1, and prints a public `gradio.live` link.
- `SD_GUIDANCE = 5.0` for SD 1.5 and the adapters (from the 1,000-caption guidance sweep); LDM-BERT
  and aMUSEd use 7.5.
- The safety checker is disabled (`safety_checker=None`), and on Kaggle the app opens a public
  `gradio.live` link: do not share that link without re-enabling the checker.

![Demo: one prompt, every model](demo_results/compare_all_umbrella.png)

`demo/app_combined.py` compare-all page ([second prompt](demo_results/compare_all_dogs.jpg); its
seven images one per model are in [`demo_results/dogs_per_model/`](demo_results/dogs_per_model/)). The FID / IS on each card are the 500-caption, g = 7.5 set
scores from the model comparison, not scores of the image shown.

## Documentation

- [Final report (PDF)](docs/final_report.pdf), [DOCX](docs/final_report.docx);
  [slides (PDF)](docs/final_presentation.pdf), [PPTX](docs/final_presentation.pptx).

- [docs/milestone_1.md](docs/milestone_1.md) — project setup and dataset preparation.
- [docs/milestone_1_artifacts.md](docs/milestone_1_artifacts.md) — what milestone 1 leaves on disk.
- [docs/milestone_2.md](docs/milestone_2.md) — conditional generation and tuning: the generation
  arms, the guidance and noise-schedule sweep, and what was excluded.
