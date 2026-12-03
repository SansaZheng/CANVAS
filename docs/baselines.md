# The twelve comparison methods

Ten were required; twelve are included so that both 2026 papers and both MLLM
baselines are represented. Every one is a *re-implementation inside this repo*
on the shared frozen CLIP ViT-L/14-336 tower, run through the same datasets,
the same 4-shot support sets, the same renderer and the same metric code as
CANVAS. That is the only way the table isolates the methods rather than the
harness.

| # | Method | Venue | Year | Family | Supervision | Reference |
|---|--------|-------|------|--------|-------------|-----------|
| 1 | PatchCore | CVPR | 2022 | patch memory bank | full-shot normals | Roth et al. |
| 2 | WinCLIP | CVPR | 2023 | CLIP + compositional prompts | zero-shot | Jeong et al. |
| 3 | WinCLIP+ | CVPR | 2023 | WinCLIP + reference memory | 4-shot | Jeong et al. |
| 4 | APRIL-GAN (VAND) | CVPR-W | 2023 | frozen CLIP + linear adapters | auxiliary-trained | Chen et al. |
| 5 | AnomalyCLIP | ICLR | 2024 | object-agnostic prompt learning | auxiliary-trained | Zhou et al. |
| 6 | AnomalyGPT | AAAI | 2024 | **MLLM** + patch decoder | 4-shot | Gu et al. |
| 7 | AdaCLIP | ECCV | 2024 | hybrid static+dynamic prompts | auxiliary-trained | Cao et al. |
| 8 | AA-CLIP | CVPR | **2025** | anomaly-aware text/visual alignment | auxiliary-trained | Ma et al. |
| 9 | Bayes-PFL | CVPR | **2025** | Bayesian prompt flow | auxiliary-trained | Qu et al. |
| 10 | UniVAD | CVPR | **2025** | training-free unified (C3+CAPM+GECM) | 4-shot | Gu et al. |
| 11 | CoPS | CVPR | **2026** | conditional prompt synthesis | auxiliary-trained | (CVPR'26 Findings) |
| 12 | AnomalyVFM | CVPR | **2026** | language-free vision foundation model | zero-shot | Fucka et al. |

Eleven of the twelve are from the last five years (2021–2026); PatchCore (2022)
is kept because it is still the strongest *full-shot* industrial detector and a
few-shot method that does not show its distance to it is hiding something.

## Training protocol for the auxiliary-trained methods

APRIL-GAN, AnomalyCLIP, AdaCLIP, AA-CLIP, Bayes-PFL and CoPS all learn a small
head on frozen CLIP using a labelled dataset *other than* the one they are
evaluated on. We follow the protocol those papers use:

* train on **MVTec-AD** → report on VisA, LOCO, MPDD, BTAD, 3D-AD, Real-IAD,
  the three medical splits and Ped2;
* train on **VisA** → report on MVTec-AD.

so no method is ever trained on its own test distribution. `scripts/train_baselines.py`
records which auxiliary set produced each checkpoint, and the results JSON
carries it per cell.

## Declared deviations

Held-fixed choices that differ from each paper's released code, all of them
consequences of running one shared backbone and one shared metric:

| Method | Deviation |
|---|---|
| *all* | shared frozen CLIP ViT-L/14-336 (QuickGELU), 448 px canvas, identical AUROC/AUPRO code, identical support sets |
| WinCLIP+ | windows {2,3}; no image-level ensembling over multi-crops |
| APRIL-GAN | adapters trained under this repo's protocol, not the released checkpoint |
| AnomalyCLIP | 12 learnable context tokens, object-agnostic word "object"; DPAM realised by the backbone's shared V-V attention |
| AdaCLIP | hybrid static+dynamic prompts kept; the HSF pixel head replaced by the shared per-stage linear adapters |
| AA-CLIP | two-stage residual design kept, including the text-anchor separation term; no released checkpoint used |
| Bayes-PFL | diagonal-Gaussian prompt flow, 8 Monte-Carlo samples |
| UniVAD | components from spherical k-means on CLIP patch features instead of SAM + Grounding-DINO (no external detector in the harness) |
| CoPS | basis-mixture conditional prompt synthesis; no multi-crop ensembling |
| AnomalyVFM | CLIP ViT-L patch features in place of DINOv2, so the backbone is held fixed across the table |
| AnomalyGPT | scoring reproduced on the shared Qwen2.5-VL reasoner with in-context normal references + patch-memory decoder, rather than the released ImageBind-LLM stack |

Because of these, the numbers here are **not** a substitute for each paper's own
reported results; they are an apples-to-apples ranking under one fixed harness.
Where a paper's published number on a dataset differs from ours, both are worth
reporting, and the gap is a statement about the harness, not about the paper.

---

## How close these re-implementations land to the published numbers

This is the table that decides how much weight the main results table can bear.
Our numbers are **4-shot**; the published few-shot numbers below are **1-shot**
(UniVAD's Table 1 reports 1-normal-shot only), so more shots should, if
anything, favour our column.

| Method | Setting | Dataset | published I-AUROC | ours | Δ |
|---|---|---|---|---|---|
| WinCLIP | zero-shot | MVTec-AD | 91.8 | 87.4 | **−4.4** |
| WinCLIP+ | 1-shot pub. / 4-shot ours | MVTec-AD | 93.1 | 95.7 | +2.6 |
| WinCLIP+ | 1-shot pub. / 4-shot ours | VisA | 83.8 | 85.2 | +1.4 |
| **UniVAD** | 1-shot pub. / 4-shot ours | MVTec-AD | **97.8** | 93.3 | **−4.5** |
| **UniVAD** | 1-shot pub. / 4-shot ours | VisA | **93.5** | 84.9 | **−8.6** |

Sources: WinCLIP zero-shot from Jeong et al., CVPR 2023; UniVAD and the WinCLIP+
rows from Table 1 of Gu et al., CVPR 2025 (`arXiv:2412.03342`).

**Our UniVAD is materially weaker than the real UniVAD**, and the reason is
stated in the deviations table above: UniVAD's C3 stage segments an image into
semantic components with **SAM + Grounding-DINO**, and we replaced that with
spherical k-means on CLIP patch features so that the whole table could run on
one frozen backbone with no external detector. Component segmentation is not a
detail of UniVAD — it is the mechanism the rest of the method is built on — so
weakening it costs a lot, and it costs more on VisA (many small objects per
image) than on MVTec-AD.

### What this means for the claims

* Comparisons **inside this harness** are sound: one backbone, one renderer, one
  set of support images, one metric implementation. "CANVAS-L beats our UniVAD"
  is a statement about the methods under identical conditions.
* Comparisons **against published numbers** are a different question, and on that
  question **CANVAS-L does not beat UniVAD at image level**: 96.4 vs 97.8 on
  MVTec-AD and 87.0 vs 93.5 on VisA. Pixel-level is comparable (96.5 vs 96.5 on
  MVTec-AD, 98.0 vs 98.2 on VisA).
* The honest summary is therefore: **CANVAS-L is the strongest method in this
  harness, and is not yet demonstrated to beat UniVAD as its authors run it.**
  Closing that gap means either giving UniVAD its SAM + Grounding-DINO stage
  back — which makes the comparison unequal in the other direction, since CANVAS
  would then be the only method without an external detector — or giving both
  methods the same component segmentation. The second is the right experiment
  and is not done here.

---

## A limitation you should weigh before reading the trained rows

Three defects were found in **our re-implementations** of the auxiliary-trained
baselines, all of them ours and not the papers':

| Method | Defect | Symptom |
|---|---|---|
| AdaCLIP | the dynamic prompt is an *offset* added to a unit-norm text anchor, but its head used PyTorch's default init, emitting a vector of norm ≈ √(2d) ≈ 39 | below chance (35.9 on MVTec `bottle`) |
| AnomalyCLIP | prompts are learned against **patch** features through the adapters, and were then applied to the **CLS** token they were never aligned with | image AUROC 37.9 while the map was a healthy 85.9 pixel AUROC |
| AA-CLIP, Bayes-PFL | the stage-1 separation regulariser / the KL term were added to the **predicted map** instead of to the **loss**, so the focal term fitted a shifted prediction | below chance on some categories (VisA `capsules` 43.6, `pcb2` 41.7) |

All four are fixed and retrained, and the harness now prints
`the image-level head is probably inverted` whenever a method's image AUROC is
below chance while its map is not — the signature all three shared.

Even so, **treat the six auxiliary-trained rows as weaker evidence than the
training-free ones.** They are trained here under a single uniform recipe (one
epoch, AdamW, lr 1e-3, focal + soft-Dice on the map) that is not any of the six
papers' actual recipe, and three of them needed a bug fix before they behaved at
all. The methods you can compare against with confidence in this table are the
ones with nothing to train:

> **PatchCore, WinCLIP, WinCLIP+, UniVAD, UniVAD(+SAM), AnomalyVFM.**

Those six run their published inference procedure on a shared frozen backbone,
and WinCLIP+ lands *above* its published 1-shot number at 4 shots, which is the
behaviour one expects when the re-implementation is sound.

---

## The fair-comparison experiment, and why it failed to settle anything

The section above blamed our UniVAD deficit (93.3 vs a published 97.8 on
MVTec-AD) on one substitution: we replaced UniVAD's C3 component segmentation —
SAM + Grounding-DINO — with spherical k-means on CLIP patch features. That was a
hypothesis, so we tested it: installed SAM (ViT-B), implemented
`UniVADSAM` (`src/canvasad/baselines/univad_sam.py`) with SAM's automatic mask
generator proposing components on query and support images, matched across
images by pooled-CLIP prototype similarity, and re-ran MVTec-AD.

| MVTec-AD | I-AUROC | P-AUROC | AUPRO |
|---|---|---|---|
| UniVAD, published (1-shot) | **97.8** | **96.5** | — |
| UniVAD, ours, k-means C3 (4-shot) | 93.32 | 94.30 | 87.12 |
| UniVAD, ours, **SAM** C3 (4-shot) | **91.18** | 93.43 | 84.57 |
| CANVAS-L (4-shot) | 96.43 | 96.53 | 92.02 |

**Giving UniVAD SAM made our version worse, not better.** The hypothesis is
refuted: the component-segmentation substitution is *not* what accounts for the
4.5-point deficit. Our SAM-based C3 is evidently a poorer reconstruction than
the k-means stand-in — UniVAD localises the object with Grounding-DINO before
segmenting inside it, and our "largest automatic masks, matched by prototype"
heuristic is not that — but the honest reading is simpler:

> **We do not know why our UniVAD underperforms its published numbers, and we
> have now falsified our own explanation for it.**

Consequences, stated plainly:

* The claim "CANVAS-L beats UniVAD" is supported **only** against our
  re-implementations (both of them). It is **not** supported against UniVAD as
  published, and this experiment did not change that.
* `univad_sam` is kept in the table as the negative result it is, not deleted.
* The baselines whose re-implementation we can actually vouch for are the ones
  that reproduce or exceed their published behaviour — WinCLIP+ at 4 shots lands
  *above* its published 1-shot number, which is the expected direction. UniVAD
  is **not** in that category, and its row should be read accordingly.
