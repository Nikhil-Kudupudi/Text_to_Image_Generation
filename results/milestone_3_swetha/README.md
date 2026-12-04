# Milestone 3 — Evaluation

**Notebook:** [`notebooks/milestone_3_swetha.ipynb`](../../notebooks/milestone_3_swetha.ipynb) ·
**Report:** [`milestone_3_report.pdf`](milestone_3_report.pdf) ·
**Results:** this folder (`tables/`, `figures/`, `logs/`, `findings.md`)

This milestone evaluates the text-to-image pipeline from milestones 1 and 2 (COCO 2017 captions → Transformer text
encoder → latent diffusion). It is run as **one controlled experiment**: every model and setting renders the
same prompts from the same starting noise, every image is scored once by every metric network, and every
comparison is a paired difference with a 95% bootstrap interval.

## Contents

1. [What the milestone asks, and where it is answered](#1-what-the-milestone-asks-and-where-it-is-answered)
2. [Architecture](#2-architecture)
3. [Experiment design](#3-experiment-design)
4. [Metrics](#4-metrics)
5. [Results](#5-results)
6. [Running it](#6-running-it)
7. [Outputs](#7-outputs)
8. [Reproducibility](#8-reproducibility)

---

## 1. What the milestone asks, and where it is answered

| Requirement | How it is answered | Notebook section |
|---|---|---|
| **FID & Inception Score**, with the number of generated and real images justified | FID, IS, KID and FD-DINOv2 on 2,000 generated images per model against 10,000 real photos. The sample size is justified four ways: FID's 1/N bias extrapolated to FID∞, the real-photo floor, KID (unbiased) as a cross-check, and how stable the model ranking is as N grows | 6.2, 7.1, 7.2 |
| **Qualitative alignment: prompt vs image** | Three independent alignment judges (one shares nothing with either generator), R-precision, object-level grounding with a detector calibrated on real photos, breakdowns by scene complexity and object category, and galleries chosen by fixed rules | 8.1 – 8.3 |
| **Parameter sensitivity: guidance scale** | A six-point guidance sweep for both models, read as realism-vs-alignment trade-off curves, with precision/recall to separate fidelity from diversity and a recommended setting chosen by a fixed rule | 9.2 |
| **Parameter sensitivity: embedding choice** | Four text conditionings on the *same* SD 1.5 denoiser: CLIP ViT-L/14 (last and penultimate layer), BERT-base and OpenCLIP ViT-H/14, the last two through trained bridges. Also compared with SD 2.1-base's built-in OpenCLIP ViT-H/14 encoder | 3, 9.3 |
| **Visualize & compare models** | SD 1.5 vs SD 2.1-base on every metric, plus a decomposition of their difference into a text-encoder part and a denoiser part | 7.2, 8, 9.3 |
| **FID on images not used for tuning** | The only trained components (the bridges) see captions only, from train2017 images that are excluded from the FID reference. The notebook asserts that there is no overlap | 1.3 |

---

## 2. Architecture

### 2.1 Three stages, each saved and resumable

```mermaid
flowchart LR
    subgraph IN["Inputs"]
        P["Milestone 1 processed/<br/>val2017 captions + 512px photos"]
        C["COCO 2017 (cocodataset.org)<br/>train2017 photos, captions,<br/>instances_val2017"]
    end
    subgraph S1["1 · Protocol"]
        PR["2,000 prompts<br/>stratified by scene complexity"]
        RF["10,000 reference photos<br/>(train2017)"]
        BR["bridge-training captions<br/>(remaining train2017)"]
        Z["per-prompt starting noise<br/>CPU generator seeded by (SEED, index)"]
    end
    subgraph S2["2 · Render bank"]
        R["16 conditions · 12,500 PNGs<br/>multi-GPU, resumable"]
    end
    subgraph S3["3 · Feature bank"]
        F["Inception · DINOv2 ·<br/>3 judges · OWLv2"]
    end
    subgraph S4["4 · Analysis"]
        A["metrics · paired bootstrap ·<br/>tables · figures · findings"]
    end
    P --> PR
    C --> RF & BR
    PR --> R
    Z --> R
    BR -->|"train bridges"| R
    R --> F
    RF --> F
    P --> F
    F --> A
```

Each stage writes to disk and skips work that is already complete, so an interrupted run picks up where it
stopped. The analysis stage reads only the stored features. Rendered images are decoded once, and only the
feature vectors are kept.

### 2.2 One conditioning path for every arm

Every image is conditioned through `prompt_embeds`, the integration point from milestone 2: the notebook
encodes the text, and the pipeline receives only the embedding. Section 2.2 checks that this path is
identical to the pipeline's own `prompt=` path (zero difference in both the embeddings and the pixels).

```mermaid
flowchart LR
    T["caption"] --> E1["CLIP ViT-L/14<br/>last layer"]
    T --> E2["CLIP ViT-L/14<br/>penultimate layer"]
    T --> E3["BERT-base"] --> B1["bridge"]
    T --> E4["OpenCLIP ViT-H/14<br/>(SD 2.1's encoder)"] --> B2["bridge"]
    E1 & E2 & B1 & B2 -->|"77 × 768 prompt_embeds"| U15["SD 1.5 denoiser<br/>+ VAE"]
    E4 -->|"77 × 1024 prompt_embeds"| U21["SD 2.1-base denoiser<br/>+ VAE"]
    U15 & U21 --> I["512 × 512 image"]
```

### 2.3 Encoder bridges

SD 1.5's denoiser reads only CLIP ViT-L/14's 77 × 768 token sequence. A **bridge** translates another
encoder's sequence into that space. It is trained by distillation on captions alone (the target is CLIP
ViT-L/14's encoding of the same caption), and nothing in the image model is trained.

```mermaid
flowchart LR
    S["source tokens<br/>(BERT or OpenCLIP-H)"] --> L["LayerNorm + Linear<br/>+ learned positions"]
    Q["77 learned queries"] --> D
    L -->|"memory (padding-masked)"| D["Transformer decoder<br/>self-attn · cross-attn · MLP"]
    D --> H["LayerNorm + Linear"] --> O["× std + mean"] --> Y["77 × 768<br/>SD 1.5 conditioning"]
```

* The two tokenizers split a caption differently, so output position *i* is not tied to input position *i*.
  The learned queries cross-attend to the whole source sequence instead.
* Targets are standardised per position and channel, because CLIP's hidden states contain a few very large
  channels that would otherwise dominate the loss. The standardisation is undone at the output.
* Fidelity on held-out captions is reported as R² and as token-wise cosine similarity, next to the
  cosine a constant "average caption" would get (`tables/bridge_training.csv`, `figures/bridge_training.png`).

### 2.4 Data kept apart

```mermaid
flowchart TB
    V["val2017<br/>(milestone 1 subset, 3,000 images)"] -->|"2,000 images"| PR["prompts + their source photos<br/>(real-photo baseline)"]
    TR["train2017 (118k images)"] -->|"10,000 sampled"| RF["FID / KID / FD-DINOv2 reference"]
    TR -->|"all other images"| BC["bridge-training captions"]
    RF -. "asserted disjoint" .- BC
    PR -. "asserted disjoint" .- TR
```

---

## 3. Experiment design

Four studies share one render bank. A *condition* is one complete generation setting, and it is rendered once
for the largest number of prompts any study asks of it.

| Study | Conditions | Prompts | Answers |
|---|---|---|---|
| **models** | SD 1.5, SD 2.1-base at guidance 7.5 | 2,000 | realism, alignment, two-model comparison |
| **guidance** | both models × w ∈ {1, 3, 5, 7.5, 10, 14} | 500 | guidance sensitivity |
| **encoders** | four text conditionings on SD 1.5, plus SD 2.1-base | 1,000 | embedding choice, model-difference decomposition |
| **sampler** | DPM-Solver++ 2M (20 steps) vs PNDM (50 steps) on SD 1.5 | 500 | justifies the fast sampler |

```mermaid
flowchart LR
    subgraph N["Nested prompt sets (every prefix keeps the complexity mix)"]
        direction LR
        A["prompts 0–499<br/>guidance + sampler studies"] --- B["prompts 500–999<br/>+ encoder study"] --- C["prompts 1000–1999<br/>+ headline models"]
    end
```

Because the sets are nested, shared settings cost nothing extra. For example, guidance 7.5 in the sweep is
the first 500 images of the headline set.

**Sampler.** DPM-Solver++ 2M with trailing timestep spacing at 20 steps was the fastest setting that matched the
50-step default in milestone 2. Section 9.1 checks that equivalence again on this prompt set, as a
paired comparison, before any other result is read.

**Prompt stratification.** Each prompt is tagged with its source photo's scene complexity (the number of
distinct COCO categories annotated in it). The tertile boundaries come from the data. The prompts are then
interleaved so that every prefix of the list keeps the strata in proportion.

---

## 4. Metrics

| Metric | Space | What it measures | Direction |
|---|---|---|---|
| **FID** | Inception-v3 pool (2048-d) | distance between real and generated feature Gaussians: realism and diversity together | ↓ |
| **FID∞** | — | FID with its 1/N bias removed by extrapolation (Chong & Forsyth, 2020) | ↓ |
| **KID** | Inception-v3 pool | unbiased squared MMD with a cubic kernel (Bińkowski et al., 2018) | ↓ |
| **Inception Score** | Inception-v3 logits | confident and varied ImageNet predictions | ↑ |
| **FD-DINOv2** | DINOv2 ViT-L/14 | Fréchet distance in a self-supervised space (Stein et al., 2023) | ↓ |
| **Precision / Recall** | DINOv2 | fidelity (generated images on the real manifold) / diversity (real images covered) (Kynkäänniemi et al., 2019) | ↑ |
| **Density / Coverage** | DINOv2 | outlier-robust precision / recall (Naeem et al., 2020) | ↑ |
| **Alignment** | CLIP ViT-L/14 · OpenCLIP ViT-H/14 · SigLIP So400m | cosine between image and prompt embeddings, also reported relative to the real photo | ↑ |
| **R-precision** | each judge | share of images closer to their own prompt than to all of 99 fixed random other prompts | ↑ |
| **Object recall** | OWLv2, calibrated on real photos | share of requested objects that the detector finds; the real photo gives the ceiling | ↑ |

**Validated, not assumed.** The notebook's FID, KID and IS are checked against `torch-fidelity`, which
re-extracts the features from the image files (`tables/metric_validation.csv`).

**Judge neutrality.** SD 1.5 is conditioned on CLIP ViT-L/14 text features, so a CLIP ViT-L/14 judge grades it in
the same space that steered its generation. The same holds for OpenCLIP ViT-H/14 and SD 2.1. SigLIP shares
neither, and it is the neutral judge used for every headline alignment claim.

**Grounding without hand-written word lists.** An object counts as *requested* when COCO's annotations put
it in the source photo **and** a caption word names it, is a WordNet hyponym of it ("woman" → person), or
is its WordNet collective noun ("people" → person). The detector's threshold maximises F1 against COCO's
labels on the real photos.

**Statistics.** Every comparison is paired on prompt index. A shared table of bootstrap resamples is
applied to both sides, and a verdict names a winner only when the 95% interval of the difference excludes zero.

---

<!-- results:start -->
## 5. Results

All numbers below are read from `tables/` by the same script that builds the report, and `findings.md` lists them with
their intervals. A difference is called a win only when its 95% paired-bootstrap interval excludes zero.

### 5.1 Headline: SD 1.5 vs SD 2.1-base (2,000 prompts, 10,000 real photos)

| set | N | FID ↓ | FID∞ ↓ | KID ×10³ ↓ | IS ↑ | FD-DINOv2 ↓ | precision ↑ | recall ↑ | density ↑ | coverage ↑ |
|---|---|---|---|---|---|---|---|---|---|---|
| SD 1.5 | 2,000 | 32.86 | 27.22 | 5.56 | 29.94 ± 2.17 | 380.1 | 0.856 | 0.781 | 0.720 | 0.799 |
| SD 2.1-base | 2,000 | 34.23 | 28.67 | 5.76 | 28.09 ± 1.82 | 413.4 | 0.852 | 0.747 | 0.734 | 0.773 |
| real photos (prompt sources) | 2,000 | 20.69 | 14.89 | 0.04 | 28.87 ± 2.51 | 210.1 | 0.925 | 0.919 | 0.970 | 0.960 |

| metric | SD 2.1-base − SD 1.5 | 95% CI | verdict |
|---|---|---|---|
| FID | +1.37 | [+0.21, +2.17] | SD 1.5 better |
| FD-DINOv2 | +33.25 | [+24.14, +40.00] | SD 1.5 better |
| KID × 10³ | +0.20 | [-0.20, +0.64] | no detectable difference |

SD 1.5 has the lower FID (32.86 vs 34.23; paired difference +1.37 [+0.21, +2.17], SD 1.5 better), and the self-supervised DINOv2 space agrees with a much larger margin (FD-DINOv2 380.1 vs 413.4, SD 1.5 better). KID shows no detectable difference (+0.20 × 10⁻³, 95% CI [-0.20, +0.64]). Precision and recall separate the two halves of FID: fidelity is the same (0.856 vs 0.852), but SD 1.5 covers more of the real distribution (recall 0.781 vs 0.747), so SD 1.5's realism advantage is a diversity advantage. Both models are still well short of real photos (precision 0.925, recall 0.919).

### 5.2 Why 2,000 generated and 10,000 real images are enough

![FID vs 1/N, KID vs N, ranking stability](figures/sample_size.png)

**How many images.** 2,000 generated images per model and 10,000 real photos. FID is biased upward at finite N, with a bias that falls as 1/N (Chong & Forsyth, 2020). Fitting FID against 1/N over 7 subset sizes from 250 to 2,000 (10 random subsets each) and extrapolating gives FID∞ = 27.22 [25.36, 29.09] for SD 1.5 and 28.67 [26.82, 30.52] for SD 2.1-base. At N = 2,000 the remaining bias is 5.64 and 5.57: large in absolute terms, but nearly equal for both models, so the gap between them at N = 2,000 (1.37) is almost the same as at N = ∞ (1.45). Three further checks say the sample is large enough for the comparisons we make. (1) The model ranking by FID agrees with the full-set ranking in ≥ 95% of random subsets from N = 707 upward, and 2,000 is 2.8× that. (2) The paired bootstrap interval of the FID difference excludes zero. (3) KID, which is unbiased, stays flat in N (Figure 1, middle) and puts the models in the same order (5.56 vs 5.76 × 10⁻³). It is noisier than FID, though: its ranking only stabilises from N = 1,414, and at N = 2,000 its paired difference shows no detectable difference. Separating the two models by KID would need more images than separating them by FID. The real-photo floor, FID 20.69 between 2,000 val2017 photos and the train2017 reference, shows how much of a generator's FID is the unavoidable cost of comparing two finite samples of COCO.

### 5.3 Metric validation

| metric | this notebook | torch-fidelity | relative difference | criterion | passed |
|---|---|---|---|---|---|
| FID | 32.86 | 32.86 | 5.6e-08 | relative difference < 0.1% | yes |
| KID, 100 subsets of 1000 | 0.00549504 | 0.00549504 | 4.7e-07 | relative difference < 1% | yes |
| KID, full set (used in this notebook) | 0.00555577 | 0.00549504 | 1.1e-02 | difference < torch-fidelity's subset spread | yes |
| Inception Score | 29.9434 | 29.6788 | 8.9e-03 | for reference (split shuffling differs) | — |

### 5.4 Alignment: three judges, one of them neutral

| judge | shares text encoder with | SD 1.5 | SD 2.1-base | real photo | R-precision (1.5 / 2.1 / real) | SD 2.1-base − SD 1.5 | 95% CI | verdict |
|---|---|---|---|---|---|---|---|---|
| CLIP ViT-L/14 | SD 1.5 | 0.2672 | 0.2642 | 0.2556 | 0.939 / 0.936 / 0.844 | -0.0030 | [-0.0042, -0.0018] | SD 1.5 better |
| OpenCLIP ViT-H/14 | SD 2.1-base | 0.3393 | 0.3545 | 0.3127 | 0.958 / 0.973 / 0.884 | +0.0152 | [+0.0134, +0.0171] | SD 2.1-base better |
| SigLIP So400m | none | 0.1655 | 0.1720 | 0.1574 | 0.939 / 0.952 / 0.894 | +0.0065 | [+0.0053, +0.0077] | SD 2.1-base better |

![alignment by judge](figures/judge_bias.png)

Alignment is the cosine between the image and caption embeddings of a judge model. SD 1.5's denoiser is conditioned on CLIP ViT-L/14 text features and SD 2.1-base's on OpenCLIP ViT-H/14, so each of those judges grades one model in the very space that steered its generation. The judges disagree exactly along that line. CLIP ViT-L/14 prefers SD 1.5 (-0.0030 [-0.0042, -0.0018]); OpenCLIP ViT-H/14 prefers SD 2.1-base by +0.0152 [+0.0134, +0.0171]. SigLIP So400m shares an encoder with neither, and it prefers SD 2.1-base by +0.0065 [+0.0053, +0.0077]. That is 2.3× less than the OpenCLIP judge claims, and opposite in sign to the CLIP judge. We therefore make every alignment claim with SigLIP. Generated images score above their own source photo under every judge (5% and 9% above it under SigLIP), with R-precision 0.939 and 0.952 against 0.894 for the real photos. A COCO caption describes only part of its photo, and a generator renders what the caption says and little else, so it is more "literal" than the photo the caption came from.

### 5.5 Object grounding

| set | all prompts | 0–2 object types | 3 object types | 4+ object types | ÷ real |
|---|---|---|---|---|---|
| SD 1.5 | 78.5% [76.9, 80.1] | 85.6% | 74.4% | 68.7% | 0.981 |
| SD 2.1-base | 80.2% [78.7, 81.7] | 86.7% | 75.7% | 72.0% | 1.002 |
| real photos (prompt sources) | 80.1% [78.4, 81.7] | 88.6% | 75.4% | 68.1% | 1.000 |

![object grounding by complexity and category](figures/object_grounding.png)

Embedding similarity cannot say which part of a prompt was missed, so we also check objects. An object is *requested* when COCO annotates it in the source photo and the caption names it, directly or through WordNet (a hyponym such as "woman" → person, or a collective noun such as "people" → person); 1,783 of the 2,000 prompts request at least one object. The OWLv2 detector's threshold is chosen to maximise F1 against COCO's labels on the real photos (F1 0.68, AP 0.76), and its recall on the real photos is the reference level for generated images. SD 2.1-base renders 80.2% of requested objects, against 78.5% for SD 1.5 (paired difference +0.017 [+0.002, +0.033], SD 2.1-base better) and 80.1% for the real photos. Recall falls with scene complexity for all three sets, from about 87% in scenes with few object types to about 70% in the most cluttered ones. The weakest categories for SD 1.5, relative to the real photo, are stop sign (0.40), car (0.69), chair (0.76), cell phone (0.78); stop signs need legible text, and the other three are small objects that clutter real scenes.

![alignment ladder](figures/gallery_alignment_ladder.png)

### 5.6 Sampler

| metric | DPM-Solver++ 2M, 20 steps | PNDM, 50 steps | difference | 95% CI | verdict |
|---|---|---|---|---|---|
| FID | 82.04 | 81.24 | +0.81 | [-0.34, +2.91] | no detectable difference |
| KID × 10³ | 6.11 | 5.94 | +0.18 | [-0.98, +0.97] | no detectable difference |
| alignment (CLIP ViT-L/14) | 0.2665 | 0.2654 | +0.0010 | [-0.0005, +0.0024] | no detectable difference |
| alignment (OpenCLIP ViT-H/14) | 0.3389 | 0.3370 | +0.0018 | [-0.0007, +0.0041] | no detectable difference |
| alignment (SigLIP So400m) | 0.1659 | 0.1645 | +0.0014 | [-0.0001, +0.0030] | no detectable difference |

### 5.7 Guidance scale

| w | FID (1.5) | SigLIP (1.5) | P / R (1.5) | FID (2.1) | SigLIP (2.1) | P / R (2.1) |
|---|---|---|---|---|---|---|
| 1 | 95.4 | 0.1200 | 0.90 / 0.65 | 92.0 | 0.1325 | 0.92 / 0.68 |
| 3 | 77.2 | 0.1595 | 0.90 / 0.89 | 78.5 | 0.1651 | 0.90 / 0.88 |
| 5 | 80.0 | 0.1630 | 0.90 / 0.88 | 80.4 | 0.1714 | 0.90 / 0.86 |
| 7.5 | 82.0 | 0.1659 | 0.90 / 0.86 | 81.5 | 0.1735 | 0.89 / 0.85 |
| 10 | 82.5 | 0.1652 | 0.91 / 0.86 | 83.1 | 0.1730 | 0.89 / 0.84 |
| 14 | 85.4 | 0.1626 | 0.89 / 0.85 | 83.7 | 0.1712 | 0.89 / 0.83 |

![guidance trade-off curves](figures/guidance_sensitivity.png)

Both models were swept over w ∈ {1, 3, 5, 7.5, 10, 14} on 500 prompts. Realism and alignment do not peak at the same w. FID is lowest at w = 3 for SD 1.5 (77.2) and at w = 3 for SD 2.1-base (78.5), while SigLIP alignment peaks at w = 7.5 and w = 7.5. Without guidance (w = 1) both models are poor on every axis: FID above 92, alignment 0.120 and 0.133, recall 0.65 and 0.68. Precision stays near 0.90 across the whole sweep, so guidance changes diversity much more than fidelity. Recall peaks at w = 3 and then falls slowly as stronger guidance narrows the images. We pick w with a fixed rule: the lowest FID among the settings whose alignment lies within the bootstrap interval of the best. The rule gives w = 7.5 for SD 1.5 and w = 7.5 for SD 2.1-base, the setting used for every other study.

![guidance strip](figures/gallery_guidance_strip.png)

### 5.8 Embedding choice

| bridge | parameters | training captions | steps × batch | minutes (T4) | held-out R² | held-out cosine | cosine of the mean caption |
|---|---|---|---|---|---|---|---|
| BERT-base → CLIP ViT-L/14 space | 29.7 M | 518,790 | 3,000 × 128 | 20.2 | 0.682 | 0.873 | 0.520 |
| OpenCLIP ViT-H/14 → CLIP ViT-L/14 space | 29.9 M | 518,790 | 3,000 × 128 | 32.8 | 0.744 | 0.901 | 0.520 |

| text conditioning | bridge R² | SigLIP ↑ | R-precision ↑ | objects found ↑ | FID ↓ | KID ×10³ ↓ | precision / recall |
|---|---|---|---|---|---|---|---|
| CLIP ViT-L/14 (native) | — | 0.1658 | 0.945 | 79.7% | 51.76 | 5.60 | 0.896 / 0.817 |
| CLIP ViT-L/14, penultimate layer | — | 0.1611 | 0.921 | 79.3% | 51.43 | 5.38 | 0.892 / 0.800 |
| BERT-base + bridge | 0.682 | 0.1430 | 0.868 | 75.6% | 50.76 | 5.17 | 0.901 / 0.775 |
| OpenCLIP ViT-H/14 + bridge | 0.744 | 0.1531 | 0.912 | 76.3% | 51.08 | 5.69 | 0.904 / 0.783 |
| SD 2.1-base (own denoiser) | — | 0.1720 | 0.961 | 81.3% | 52.24 | 5.78 | 0.897 / 0.788 |

![embedding choice](figures/embedding_choice.png)

On the same 1,000 prompts, SD 1.5's native CLIP ViT-L/14 conditioning gives the best alignment of any encoder on its denoiser (SigLIP 0.1658, R-precision 0.945, objects 79.7%). The penultimate CLIP layer, often used as "CLIP skip", costs 0.0048 in alignment. The OpenCLIP ViT-H/14 bridge costs 0.0127, and the BERT bridge 0.0228, with R-precision falling to 0.868 and object recall to 75.6%. This is the ordering the encoders' pre-training predicts: BERT was trained on text alone, while the two CLIP-family encoders were trained against images. FID moves in the opposite direction, but by less than one point (BERT -1.00 [-3.20, -0.49], OpenCLIP -0.68 [-2.87, -0.05]). Bridged conditionings are pulled toward the average caption, so they produce slightly more generic COCO-like scenes, which match COCO's statistics a little better without following the prompt as well. SD 2.1-base with its own denoiser has the best alignment of all (0.1720).

![embedding strip](figures/gallery_embedding_strip.png)

### 5.9 Where the model difference comes from

| metric | SD 1.5 | text-encoder part | denoiser part | SD 2.1-base | total |
|---|---|---|---|---|---|
| alignment (SigLIP So400m) | 0.1658 | -0.0127 | +0.0189 | 0.1720 | +0.0062 |
| object recall | 0.7967 | -0.0335 | +0.0500 | 0.8133 | +0.0166 |
| FID | 51.76 | -0.68 | +1.16 | 52.24 | +0.48 |
| KID × 10³ | 5.60 | +0.09 | +0.09 | 5.78 | +0.18 |

![decomposition](figures/model_difference_decomposition.png)

The OpenCLIP ViT-H/14 bridge is an intermediate point between the two models: SD 2.1-base's text encoder on SD 1.5's denoiser. That splits the SD 2.1-base − SD 1.5 difference into a text-encoder part (SD 1.5 → bridge) and a denoiser part (bridge → SD 2.1-base). In SigLIP alignment the total +0.0062 is -0.0127 from the encoder and +0.0189 from the denoiser. In object recall the total +0.017 is -0.033 + +0.050, and in FID +0.48 is -0.68 + +1.16. SD 2.1-base's better prompt-following therefore comes from its denoiser, trained jointly with that encoder, and not from the encoder itself. The encoder part is measured through a learned bridge (R² 0.74), so it includes the bridge's approximation error. The conclusion would only reverse if that error alone were larger than the whole denoiser part.

### 5.10 Limitations

Both generators were pre-trained on web-scale image-text data that may include COCO photos, which this evaluation cannot exclude. COCO captions are short, so alignment here measures whether the main content is rendered, not compositional detail. The detector is imperfect (F1 0.68 on real photos); comparing against its recall on the real photo, rather than against the labels, cancels its bias to first order but not exactly. The encoder study compares encoders through bridges trained for 3,000 steps, so it bounds what a fully fine-tuned encoder swap could reach from below.
<!-- results:end -->

---

## 6. Running it

### On Kaggle (the reported run)

1. **Create → New Notebook → File → Import Notebook**, and upload `notebooks/milestone_3_swetha.ipynb`.
2. **Add Input:** milestone 1's processed dataset (the folder with `pairs.parquet` and `images_512/`). It is found
   wherever Kaggle mounts it. Nothing else needs attaching: the notebook fetches COCO 2017's official annotation
   archive and the 10,000 sampled train2017 reference photos from cocodataset.org (about 1.9 GB), and caches them
   under the working directory. A local COCO copy is used instead when one is present.
3. **Session options:** Accelerator **GPU T4 × 2**, Internet **on**, Persistence **Files only** (so that renders
   and features survive a restart, and a re-run resumes instead of starting over).
4. **Save Version → Save & Run All.**
5. When the run finishes, download `milestone_3/milestone_3_results.zip` from the output tab. It holds this
   folder's `tables/`, `figures/`, `logs/`, `findings.md` and `run_manifest.json`.

**Compute.** 12,500 images (16 conditions) split across two T4s, plus bridge training, feature extraction
and analysis. The reported run took 6.5 hours, well inside Kaggle's 12-hour session limit. A re-run with an
earlier run's output attached as input skips every finished image and feature and only redoes the analysis. The exact GPU time per
image is measured and logged in `logs/render_log.csv`. Rendered images take about 6 GB under `/kaggle/working`.

### Smoke test (CPU, minutes)

`M3_PROFILE=smoke` swaps every network for a tiny random-weight stand-in and shrinks every count. It
executes every cell, which makes it a quick code check before spending GPU hours. Its numbers mean nothing.

```bash
M3_PROFILE=smoke M3_INPUT_ROOT=<folder with the two inputs> M3_WORK_ROOT=<scratch folder> \
    jupyter nbconvert --to notebook --execute notebooks/milestone_3_swetha.ipynb --output smoke.ipynb
```

---

## 7. Outputs

| File | Content |
|---|---|
| `milestone_3_report.pdf` | the report: methods, results, tables and figures |
| `findings.md` | every headline result, composed from the tables, with its interval and verdict |
| `tables/prompts.csv` | the prompts, their complexity stratum, the objects in the source photo and the requested objects |
| `tables/data_split.json` | counts for prompts, reference photos and bridge-training captions, plus the overlap checks |
| `tables/metric_validation.csv` | FID / KID / IS against `torch-fidelity` |
| `tables/fid_vs_n.csv`, `sample_size.json`, `ranking_stability.csv` | the sample-size analysis |
| `tables/realism_headline.csv`, `realism_model_difference.csv` | headline realism table and paired model differences |
| `tables/alignment_by_judge.csv`, `judge_model_difference.csv` | alignment and R-precision per judge |
| `tables/detector_calibration.json`, `object_grounding*.csv` | detector calibration and object-level grounding |
| `tables/sampler_equivalence.csv` | DPM-Solver++ vs PNDM |
| `tables/guidance_sweep.csv`, `guidance_recommended.json` | guidance sensitivity |
| `tables/bridge_training.csv`, `embedding_choice*.csv`, `model_difference_decomposition.csv` | embedding choice |
| `figures/*.png` | every plot and gallery in the notebook |
| `logs/render_log.csv`, `logs/*_training.csv` | GPU time per batch and bridge training curves |
| `run_manifest.json` | profile, seed, configuration, repositories used, library versions, hardware |

---

## 8. Reproducibility

* **One seed** (`SEED = 42`) drives every random choice: the prompt draw, the reference sample, the starting noise,
  the R-precision negatives and every bootstrap.
* **Starting noise** comes from a CPU generator seeded by `(SEED, prompt index)`. It is identical across
  configurations, GPUs, batch sizes and machines.
* **Models** are loaded from a list of candidate repositories, and the one actually used is recorded in
  `run_manifest.json` along with every library version.
* **Library compatibility.** The text-conditioning code reads the CLIP final layer norm from whichever module
  layout the installed `transformers` uses, and the embedding helpers accept both the tensor (v4) and
  pooled-output (v5) return types. The notebook has been executed end to end under the smoke profile with
  `transformers` 5 and `diffusers` 0.43.

### References

Bińkowski et al., *Demystifying MMD GANs*, ICLR 2018 · Chong & Forsyth, *Effectively Unbiased FID and Inception
Score and Where to Find Them*, CVPR 2020 · Heusel et al., *GANs Trained by a Two Time-Scale Update Rule Converge
to a Local Nash Equilibrium*, NeurIPS 2017 · Kynkäänniemi et al., *Improved Precision and Recall Metric for
Assessing Generative Models*, NeurIPS 2019 · Naeem et al., *Reliable Fidelity and Diversity Metrics for
Generative Models*, ICML 2020 · Salimans et al., *Improved Techniques for Training GANs*, NeurIPS 2016 · Stein
et al., *Exposing Flaws of Generative Model Evaluation Metrics and Their Unfair Treatment of Diffusion Models*,
NeurIPS 2023 · Lu et al., *DPM-Solver++*, 2022 · Minderer et al., *Scaling Open-Vocabulary Object Detection
(OWLv2)*, NeurIPS 2023 · Zhai et al., *Sigmoid Loss for Language Image Pre-Training (SigLIP)*, ICCV 2023 ·
Oquab et al., *DINOv2*, TMLR 2024.
