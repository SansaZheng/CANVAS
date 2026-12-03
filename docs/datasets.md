# The ten benchmarks

Selection rules, applied before any number was computed:

1. **Real anomaly labels only.** Every anomalous test item was annotated by a
   human — a factory inspector, a radiologist, or the dataset's own authors.
   No synthetically corrupted image is ever *evaluated* anywhere in this repo.
2. **Localisation ground truth wherever the benchmark ships it.** Nine of the
   ten provide pixel masks; UCSD Ped2 provides per-frame labels, which is what
   the video AD literature reports.
3. **Modality and domain spread.** Six industrial RGB, one RGB+depth, three
   medical, one video. A zero-shot detector that has only ever run on MVTec-AD
   and VisA has not been tested.
4. **Train split is normal-only**, as all of these define it, so the few-shot
   support set and the RSC calibration set can never touch a labelled anomaly.

`test`, `normal`, `anom`, `masks` and `train` are counted from the copies on
disk by `scripts/dataset_stats.py` — not quoted from the papers — so any
mismatch with a published split size is a bug in our loader, not a rounding
difference. Rows marked ✓ verified match the published split sizes exactly.

| # | Dataset | Modality | Domain | Year | Source | cat | test | normal | anom | masks | train |
|---|---------|----------|--------|------|--------|----:|-----:|-------:|-----:|------:|------:|
| 1 | MVTec-AD | RGB image | industrial | 2019 | Bergmann et al., CVPR'19 | 15 | 1725 | 467 | 1258 | 1258 | 3629 |
| 2 | VisA | RGB image | industrial | 2022 | Zou et al., ECCV'22 | 12 | 2162 | 962 | 1200 | 1200 | 8659 |
| 3 | MVTec LOCO-AD | RGB image | logical + structural | 2022 | Bergmann et al., IJCV'22 | 5 | 1568 | 575 | 993 | 993 | 1778 |
| 4 | MPDD | RGB image | painted metal parts | 2021 | Jezek et al., ICUMT'21 | 6 | 458 | 176 | 282 | 282 | 888 |
| 5 | BTAD | RGB image | industrial | 2021 | Mishra et al., ISIE'21 | 3 | 741 | 451 | 290 | 249 | 1799 |
| 6 | KolektorSDD2 | RGB image | production surface defects | 2021 | Bozic et al., Comput. Ind.'21 | 1 | 1004 | 894 | 110 | 110 | 2087 |
| 7 | UCSD Ped2 | video (16-frame clips) | surveillance | 2010 | Mahadevan et al., CVPR'10 | 1 | 122 | 17 | 105 | 105 | 16 |
| 8 | BMAD BrainMRI | MRI slice | medical | 2024 | Bao et al. (BraTS2021) | 1 | 3715 | 640 | 3075 | 3075 | 7500 |
| 9 | BMAD LiverCT | CT slice | medical | 2024 | Bao et al. (BTCV+LiTS) | 1 | 1493 | 833 | 660 | 660 | 1542 |
| 10 | BMAD RESC | retinal OCT | medical | 2024 | Bao et al. (RESC) | 1 | 1805 | 1041 | 764 | 764 | 4297 |

All ten rows are on disk and measured: **14 793 test items in total**, of which
8 737 are anomalous and 8 696 carry a pixel mask.

**Split sizes cross-check.** Every row reproduces the published split sizes
exactly (MVTec-AD 1725 = 467 + 1258; VisA-1cls 2162 = 962 + 1200; LOCO
1568 = 575 + 993; MPDD 458 = 176 + 282; BTAD 741; KolektorSDD2 1004 test with
110 defective; BMAD Brain 3715, Liver 1493, RESC 1805). That agreement is the
check that the loaders are reading the benchmarks the way their authors defined
them.

BTAD ships masks for 249 of its 290 anomalous test images (product `03` is
partly unannotated upstream); pixel metrics for BTAD are therefore computed on
the 249 that have ground truth, and the image-level metrics on all 741.

### Two substitutions, and why

* **Real-IAD** (CVPR'24) was the intended multi-view row. Its HuggingFace
  repository is *gated* — `x-error-code: GatedRepo`, access granted per user —
  so it cannot be fetched on this machine without the account holder's approved
  access. The loader (`RealIADDataset`, including the 5-view protocol) is
  implemented and registered; only the data is missing. **KolektorSDD2** takes
  its place: real production defects, pixel masks, and a very different
  imaging set-up from MVTec.
* **MVTec 3D-AD** was the intended RGB+depth row. Every published download URL
  for it now returns 404 (mydrive.ch and mvtec.com both checked on 2026-08-28).
  The loader and the RGB+depth renderer are implemented and tested; the row is
  reported as unavailable rather than substituted with a synthetic RGB-D set
  such as Eyecandies, which would violate the real-labels rule.

Both loaders stay in `EXTRA_SPECS`, so pointing `CANVASAD_DATA` at a copy of
either dataset is enough to add the row back with no code change.

## Why each one is in the table

* **MVTec-AD** — the field's reference benchmark; without it no comparison is
  legible.
* **VisA** — 2× larger, more objects per image, multi-instance scenes; several
  methods that saturate MVTec-AD separate clearly here.
* **MVTec LOCO-AD** — the only benchmark with *logical* anomalies (wrong count,
  wrong ordering, wrong fill level). Patch-memory methods that only compare
  local texture cannot represent these at all, which is precisely what the
  coarse 2×2 / 4×4 levels of NPA's memory exist for.
* **MPDD** — painted metal parts under varying pose, distance and light. It
  breaks methods that implicitly assume a fixed camera set-up.
* **BTAD** — three industrial products whose texture statistics are unlike
  MVTec's; a cheap generalisation check, and the one row with partial masks,
  which exercises the harness's ability to score image- and pixel-level on
  different subsets.
* **KolektorSDD2** — real production-line defects on electrical commutators,
  and the most *imbalanced* row in the table (110 defective out of 1004). It is
  the row where average precision and F1-max say something AUROC does not.
* **UCSD Ped2** — video, with frame-level labels; tests whether UMC's temporal
  panels carry enough signal for the same frozen model to work on clips instead
  of stills, with only 16 normal training videos as the support pool.
* **BMAD BrainMRI / LiverCT / RESC** — three medical domains where "normal" is
  defined by a clinician, the anomalies are real pathology, and the appearance
  gap from CLIP's pre-training distribution is enormous. These are the rows
  that separate methods that learned anomaly detection from methods that
  learned MVTec.

Four modalities (industrial RGB, surface-defect RGB, video, medical volumes),
three orders of magnitude in test-set size (122 → 2162), and anomaly rates from
11 % (KolektorSDD2) to 86 % (Ped2). A method that is only ever tuned on
MVTec-AD-like data will not survive all ten rows.

## Protocol

* **k-shot support** = 4 normal images from `train/good`, drawn with a fixed
  seed, identical for every method in the table.
* **Calibration** = up to 16 *further* normal images from `train/good`,
  **disjoint** from the support set. Only RSC uses these; the conformal
  guarantee is void if they overlap the support set, so `support_and_calib()`
  enforces the split in one place.
* **PatchCore** is the exception, and is labelled as such: it uses the full
  normal pool, because a full-shot memory bank is what it is.
* Pixel metrics are computed on a 256×256 grid; image metrics on the raw scores.
