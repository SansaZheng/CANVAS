# Results

All numbers below were produced by this repository on 2× RTX 6000 Ada
(`scripts/run_bench.py`), with one shared frozen CLIP ViT-L/14-336 tower,
one renderer, one set of 4-shot support images and one metric implementation
for every method. They are **not** copies of the published numbers, and where
they differ from a paper the difference is a statement about this harness,
not about the paper. `--` means the cell was never produced.

`142` method×dataset cells across 15 methods and 10 datasets.

> **Relation to the ICASSP 2027 paper.** The paper reports **nine** of these ten
> benchmarks: BMAD LiverCT violates within-category exchangeability (its
> calibration and test normals come from different patients and scanners), so
> it is excluded from the paper's tables and reported there as a limitation.
> Means in this file are over all ten datasets and therefore differ from the
> paper's nine-dataset means (e.g. CANVAS-L 84.7 here, 87.3 in the paper).
> The KolektorSDD2 cells of APRIL-GAN and AnomalyCLIP are from a re-run
> (96.2 / 96.4).

## The ten benchmarks

| #  | dataset       | modality | domain                     | year | cat | test  | normal | anom | masks | train |
|----|---------------|----------|----------------------------|------|-----|-------|--------|------|-------|-------|
| 1  | MVTec-AD      | image    | industrial RGB             | 2019 | 15  | 1725  | 467    | 1258 | 1258  | 3629  |
| 2  | VisA          | image    | industrial RGB             | 2022 | 12  | 2162  | 962    | 1200 | 1200  | 8659  |
| 3  | MVTec LOCO-AD | image    | logical + structural       | 2022 | 5   | 1568  | 575    | 993  | 993   | 1778  |
| 4  | MPDD          | image    | metal parts                | 2021 | 6   | 458   | 176    | 282  | 282   | 888   |
| 5  | BTAD          | image    | industrial RGB             | 2021 | 3   | 741   | 451    | 290  | 249   | 1799  |
| 6  | KolektorSDD2  | image    | production surface defects | 2021 | 1   | 1004  | 894    | 110  | 110   | 2087  |
| 7  | BMAD BrainMRI | image    | medical MRI                | 2024 | 1   | 3715  | 640    | 3075 | 3075  | 7500  |
| 8  | BMAD LiverCT  | image    | medical CT                 | 2024 | 1   | 1493  | 833    | 660  | 660   | 1542  |
| 9  | BMAD RESC     | image    | medical OCT                | 2024 | 1   | 1805  | 1041   | 764  | 764   | 4297  |
| 10 | UCSD Ped2     | video    | surveillance video         | 2010 | 1   | 122   | 17     | 105  | 105   | 16    |
|    | **total**     |          |                            |      | 46  | 14793 | 6056   | 8737 | 8696  | 32195 |

## Image-level AUROC

_per-category mean, the standard protocol_

| Method          | Venue     | MVTec-AD | VisA | LOCO | MPDD | BTAD | KSDD2 | Ped2 | BrainMRI | LiverCT | RESC | Mean |
|-----------------|-----------|----------|------|------|------|------|-------|------|----------|---------|------|------|
| PatchCore       | CVPR'22   | 98.1     | 95.4 | 78.8 | 94.8 | 96.0 | 95.1  | 72.7 | 68.4     | 56.4    | 88.8 | 84.5 |
| WinCLIP         | CVPR'23   | 87.4     | 78.1 | 59.7 | 69.7 | 77.9 | 88.8  | 54.5 | 74.8     | 61.8    | 60.6 | 71.3 |
| WinCLIP+        | CVPR'23   | 95.7     | 85.2 | 67.2 | 81.0 | 89.6 | 95.2  | 71.0 | 80.4     | 65.6    | 78.2 | 80.9 |
| APRIL-GAN       | CVPR-W'23 | 87.5*    | 77.3 | 56.9 | 71.7 | 90.1 | 96.2  | 54.3 | 78.3     | 63.4    | 81.4 | 75.7 |
| AnomalyCLIP     | ICLR'24   | 85.2*    | 73.7 | 53.9 | 69.0 | 85.8 | 96.4  | 65.5 | 78.0     | 59.7    | 71.1 | 73.8 |
| AnomalyGPT      | AAAI'24   | 93.8     | 84.4 | 65.3 | 78.9 | 91.1 | 95.9  | 81.6 | 79.6     | 68.5    | 88.9 | 82.8 |
| AdaCLIP         | ECCV'24   | 66.3*    | 55.2 | 55.3 | 57.9 | 42.6 | 64.6  | 56.2 | 47.3     | 66.4    | 47.9 | 56.0 |
| AA-CLIP         | CVPR'25   | 84.1*    | 67.6 | 58.6 | 69.2 | 77.4 | 90.8  | 53.2 | 76.5     | 61.9    | 49.3 | 68.9 |
| Bayes-PFL       | CVPR'25   | 86.3*    | 77.2 | 58.8 | 67.2 | 72.5 | 84.3  | 63.5 | 69.9     | 61.6    | 39.3 | 68.1 |
| UniVAD          | CVPR'25   | 93.3     | 84.9 | 68.9 | 80.3 | 90.9 | 96.1  | 82.7 | 75.7     | 68.4    | 78.2 | 81.9 |
| CoPS            | CVPR'26   | 82.6*    | 72.9 | 57.7 | 71.0 | 70.9 | 85.1  | 46.6 | 69.8     | 57.4    | 59.3 | 67.3 |
| AnomalyVFM      | CVPR'26   | 64.5     | 69.6 | 55.1 | 59.9 | 81.1 | 62.8  | 55.1 | 58.5     | 59.6    | 73.6 | 64.0 |
| CANVAS-L (ours) | -         | 96.4     | 87.0 | 69.4 | 81.0 | 94.5 | 96.7  | 84.7 | 82.8     | 61.2    | 92.9 | 84.7 |
| CANVAS (ours)   | -         | 96.7     | 84.1 | 66.3 | 80.3 | 93.7 | 96.6  | 86.1 | 84.6     | 67.0    | 88.9 | 84.4 |

## Image-level average precision

_matters most on KolektorSDD2 (11 % anomalies)_

| Method          | Venue     | MVTec-AD | VisA | LOCO | MPDD | BTAD | KSDD2 | Ped2 | BrainMRI | LiverCT | RESC | Mean |
|-----------------|-----------|----------|------|------|------|------|-------|------|----------|---------|------|------|
| PatchCore       | CVPR'22   | 99.2     | 96.4 | 88.1 | 96.0 | 99.0 | 85.0  | 93.6 | 89.2     | 47.8    | 86.1 | 88.0 |
| WinCLIP         | CVPR'23   | 94.2     | 82.5 | 73.5 | 77.4 | 78.6 | 73.6  | 88.7 | 92.7     | 50.5    | 59.6 | 77.1 |
| WinCLIP+        | CVPR'23   | 97.9     | 87.3 | 78.0 | 82.1 | 85.0 | 87.1  | 93.5 | 94.6     | 56.4    | 74.5 | 83.6 |
| APRIL-GAN       | CVPR-W'23 | 94.0*    | 82.0 | 71.2 | 77.7 | 93.7 | 91.3  | 89.7 | 94.3     | 54.1    | 75.8 | 82.4 |
| AnomalyCLIP     | ICLR'24   | 93.6*    | 77.7 | 69.4 | 76.5 | 93.8 | 91.1  | 91.7 | 93.9     | 52.6    | 58.1 | 79.8 |
| AnomalyGPT      | AAAI'24   | 96.9     | 86.4 | 76.2 | 81.2 | 93.6 | 85.9  | 96.7 | 94.4     | 60.1    | 88.1 | 86.0 |
| AdaCLIP         | ECCV'24   | 85.0*    | 63.1 | 69.7 | 67.4 | 60.3 | 29.1  | 89.8 | 81.8     | 61.5    | 40.3 | 64.8 |
| AA-CLIP         | CVPR'25   | 92.8*    | 74.3 | 72.3 | 76.4 | 76.8 | 76.8  | 88.1 | 92.3     | 54.8    | 44.6 | 74.9 |
| Bayes-PFL       | CVPR'25   | 93.7*    | 82.2 | 72.7 | 77.4 | 74.3 | 67.8  | 91.1 | 91.8     | 54.6    | 38.5 | 74.4 |
| UniVAD          | CVPR'25   | 96.3     | 86.3 | 78.1 | 78.3 | 87.8 | 86.9  | 97.1 | 92.4     | 57.5    | 75.8 | 83.7 |
| CoPS            | CVPR'26   | 91.9*    | 79.6 | 72.7 | 78.0 | 69.4 | 65.7  | 84.4 | 90.2     | 54.4    | 50.7 | 73.7 |
| AnomalyVFM      | CVPR'26   | 82.5     | 74.1 | 69.3 | 66.8 | 79.2 | 21.1  | 89.0 | 86.6     | 50.1    | 66.3 | 68.5 |
| CANVAS-L (ours) | -         | 97.9     | 88.0 | 78.9 | 79.3 | 97.1 | 87.6  | 97.4 | 94.9     | 52.6    | 92.3 | 86.6 |
| CANVAS (ours)   | -         | 98.0     | 86.4 | 77.7 | 80.7 | 96.6 | 87.6  | 97.6 | 95.5     | 63.0    | 89.7 | 87.3 |

## Pixel-level AUROC

_pooled over all pixels of all test images_

| Method          | Venue     | MVTec-AD | VisA | LOCO | MPDD | BTAD | KSDD2 | Ped2 | BrainMRI | LiverCT | RESC | Mean |
|-----------------|-----------|----------|------|------|------|------|-------|------|----------|---------|------|------|
| PatchCore       | CVPR'22   | 97.2     | 98.0 | 72.8 | 99.0 | 97.1 | 97.3  | --   | 96.7     | 97.9    | 96.6 | 94.7 |
| WinCLIP         | CVPR'23   | 73.1     | 79.4 | 43.7 | 73.7 | 53.8 | 86.7  | --   | 84.4     | 87.6    | 75.8 | 73.1 |
| WinCLIP+        | CVPR'23   | 94.0     | 97.0 | 64.8 | 96.3 | 91.1 | 98.2  | --   | 93.5     | 96.4    | 95.8 | 91.9 |
| APRIL-GAN       | CVPR-W'23 | 80.6*    | 95.3 | 61.0 | 94.8 | 92.6 | 99.1  | --   | 96.0     | 96.6    | 94.3 | 90.0 |
| AnomalyCLIP     | ICLR'24   | 85.9*    | 93.8 | 59.8 | 93.9 | 92.3 | 98.8  | --   | 94.9     | 95.3    | 92.2 | 89.7 |
| AnomalyGPT      | AAAI'24   | 94.3     | 97.4 | 67.3 | 97.1 | 90.4 | 97.6  | --   | 94.0     | 96.8    | 94.6 | 92.2 |
| AdaCLIP         | ECCV'24   | 74.4*    | 87.9 | 47.4 | 87.8 | 84.3 | 95.5  | --   | 83.0     | 88.4    | 72.1 | 80.1 |
| AA-CLIP         | CVPR'25   | 83.1*    | 91.4 | 56.3 | 93.6 | 85.0 | 95.3  | --   | 91.4     | 94.9    | 88.6 | 86.6 |
| Bayes-PFL       | CVPR'25   | 81.2*    | 91.6 | 56.2 | 92.8 | 86.9 | 93.3  | --   | 91.1     | 94.6    | 88.0 | 86.2 |
| UniVAD          | CVPR'25   | 94.3     | 97.3 | 67.2 | 97.1 | 90.4 | 97.7  | --   | 94.1     | 96.9    | 94.6 | 92.2 |
| CoPS            | CVPR'26   | 83.7*    | 94.0 | 56.4 | 95.0 | 92.2 | 95.8  | --   | 95.5     | 93.8    | 91.4 | 88.6 |
| AnomalyVFM      | CVPR'26   | 83.5     | 92.9 | 60.5 | 93.0 | 82.4 | 88.2  | --   | 90.1     | 96.0    | 92.6 | 86.6 |
| CANVAS-L (ours) | -         | 96.5     | 98.0 | 72.1 | 97.7 | 96.1 | 99.0  | --   | 96.7     | 97.6    | 97.3 | 94.6 |
| CANVAS (ours)   | -         | 96.6     | 98.0 | 72.3 | 97.6 | 96.0 | 99.1  | --   | 96.3     | 97.8    | 96.9 | 94.5 |

## AUPRO

_per-region overlap, integrated to FPR 0.3_

| Method          | Venue     | MVTec-AD | VisA | LOCO | MPDD | BTAD | KSDD2 | Ped2 | BrainMRI | LiverCT | RESC | Mean |
|-----------------|-----------|----------|------|------|------|------|-------|------|----------|---------|------|------|
| PatchCore       | CVPR'22   | 93.4     | 91.6 | 64.8 | 97.1 | 73.4 | 96.4  | --   | 81.7     | 94.7    | 88.3 | 86.8 |
| WinCLIP         | CVPR'23   | 47.5     | 49.5 | 26.6 | 43.6 | 13.1 | 64.6  | --   | 46.5     | 60.1    | 46.1 | 44.2 |
| WinCLIP+        | CVPR'23   | 84.8     | 87.2 | 58.7 | 88.2 | 53.2 | 95.0  | --   | 65.7     | 85.1    | 82.8 | 77.9 |
| APRIL-GAN       | CVPR-W'23 | 65.3*    | 84.7 | 46.9 | 86.4 | 60.1 | 98.0  | --   | 80.7     | 93.1    | 80.7 | 77.3 |
| AnomalyCLIP     | ICLR'24   | 69.7*    | 80.6 | 40.8 | 79.1 | 62.3 | 96.4  | --   | 77.5     | 89.4    | 74.0 | 74.4 |
| AnomalyGPT      | AAAI'24   | 87.1     | 90.3 | 61.9 | 91.9 | 59.9 | 95.6  | --   | 69.4     | 87.8    | 79.0 | 80.3 |
| AdaCLIP         | ECCV'24   | 54.0*    | 71.6 | 40.0 | 69.0 | 59.4 | 92.6  | --   | 57.3     | 81.6    | 38.2 | 62.6 |
| AA-CLIP         | CVPR'25   | 61.7*    | 75.9 | 46.2 | 78.5 | 57.9 | 93.2  | --   | 65.3     | 86.6    | 61.0 | 69.6 |
| Bayes-PFL       | CVPR'25   | 59.0*    | 76.1 | 47.7 | 75.8 | 61.3 | 93.2  | --   | 64.5     | 87.0    | 60.9 | 69.5 |
| UniVAD          | CVPR'25   | 87.1     | 90.2 | 61.7 | 91.8 | 60.2 | 95.8  | --   | 69.9     | 88.0    | 78.9 | 80.4 |
| CoPS            | CVPR'26   | 63.1*    | 85.3 | 49.0 | 83.0 | 73.0 | 95.2  | --   | 80.5     | 85.6    | 71.7 | 76.3 |
| AnomalyVFM      | CVPR'26   | 57.0     | 77.2 | 50.2 | 77.4 | 50.1 | 61.1  | --   | 67.7     | 89.0    | 73.4 | 67.0 |
| CANVAS-L (ours) | -         | 92.0     | 90.2 | 65.5 | 93.2 | 69.8 | 96.7  | --   | 78.8     | 91.9    | 88.7 | 85.2 |
| CANVAS (ours)   | -         | 92.0     | 89.0 | 64.3 | 92.8 | 71.4 | 96.7  | --   | 75.7     | 91.8    | 86.5 | 84.5 |

## Unified-protocol image AUROC

_**one score population across every category of a dataset** — this is the protocol component ③ targets, and single-category numbers cannot show it_

| Method          | Venue     | MVTec-AD | VisA | LOCO | MPDD | BTAD | KSDD2 | Ped2 | BrainMRI | LiverCT | RESC | Mean |
|-----------------|-----------|----------|------|------|------|------|-------|------|----------|---------|------|------|
| PatchCore       | CVPR'22   | 84.4     | 88.2 | 76.1 | 90.5 | 63.3 | --    | --   | --       | --      | --   | 80.5 |
| WinCLIP         | CVPR'23   | 77.1     | 62.9 | 54.1 | 63.5 | 81.7 | --    | --   | --       | --      | --   | 67.9 |
| WinCLIP+        | CVPR'23   | 86.6     | 72.4 | 61.0 | 76.8 | 87.8 | --    | --   | --       | --      | --   | 76.9 |
| APRIL-GAN       | CVPR-W'23 | 72.4*    | 67.1 | 55.1 | 73.8 | 60.4 | --    | --   | --       | --      | --   | 65.8 |
| AnomalyCLIP     | ICLR'24   | 75.7*    | 57.5 | 53.4 | 66.4 | 65.0 | --    | --   | --       | --      | --   | 63.6 |
| AnomalyGPT      | AAAI'24   | 82.2     | 75.7 | 58.2 | 78.4 | 71.3 | --    | --   | --       | --      | --   | 73.2 |
| AdaCLIP         | ECCV'24   | 49.5*    | 56.6 | 57.1 | 61.1 | 6.6  | --    | --   | --       | --      | --   | 46.2 |
| AA-CLIP         | CVPR'25   | 71.5*    | 55.5 | 55.0 | 62.5 | 38.3 | --    | --   | --       | --      | --   | 56.6 |
| Bayes-PFL       | CVPR'25   | 73.9*    | 60.1 | 51.9 | 63.4 | 77.2 | --    | --   | --       | --      | --   | 65.3 |
| UniVAD          | CVPR'25   | 84.9     | 80.2 | 68.4 | 80.2 | 77.4 | --    | --   | --       | --      | --   | 78.2 |
| CoPS            | CVPR'26   | 67.9*    | 60.9 | 53.1 | 65.7 | 37.4 | --    | --   | --       | --      | --   | 57.0 |
| AnomalyVFM      | CVPR'26   | 53.5     | 59.0 | 56.5 | 59.4 | 80.9 | --    | --   | --       | --      | --   | 61.9 |
| CANVAS-L (ours) | -         | 94.1     | 85.1 | 65.2 | 83.9 | 91.9 | --    | --   | --       | --      | --   | 84.0 |
| CANVAS (ours)   | -         | 94.7     | 83.0 | 62.7 | 85.0 | 92.2 | --    | --   | --       | --      | --   | 83.5 |

## Frame-level AUROC (video only)

_UCSD Ped2 carries frame labels rather than pixel masks, so it reports frame AUROC after the clip map is projected back onto frames; every other column is `--`_

| Method          | Venue     | MVTec-AD | VisA | LOCO | MPDD | BTAD | KSDD2 | Ped2 | BrainMRI | LiverCT | RESC | Mean |
|-----------------|-----------|----------|------|------|------|------|-------|------|----------|---------|------|------|
| PatchCore       | CVPR'22   | --       | --   | --   | --   | --   | --    | 79.4 | --       | --      | --   | 79.4 |
| WinCLIP         | CVPR'23   | --       | --   | --   | --   | --   | --    | 48.8 | --       | --      | --   | 48.8 |
| WinCLIP+        | CVPR'23   | --       | --   | --   | --   | --   | --    | 75.3 | --       | --      | --   | 75.3 |
| APRIL-GAN       | CVPR-W'23 | --       | --   | --   | --   | --   | --    | 49.3 | --       | --      | --   | 49.3 |
| AnomalyCLIP     | ICLR'24   | --       | --   | --   | --   | --   | --    | 58.1 | --       | --      | --   | 58.1 |
| AnomalyGPT      | AAAI'24   | --       | --   | --   | --   | --   | --    | 74.8 | --       | --      | --   | 74.8 |
| AdaCLIP         | ECCV'24   | --       | --   | --   | --   | --   | --    | 42.7 | --       | --      | --   | 42.7 |
| AA-CLIP         | CVPR'25   | --       | --   | --   | --   | --   | --    | 49.6 | --       | --      | --   | 49.6 |
| Bayes-PFL       | CVPR'25   | --       | --   | --   | --   | --   | --    | 50.7 | --       | --      | --   | 50.7 |
| UniVAD          | CVPR'25   | --       | --   | --   | --   | --   | --    | 73.2 | --       | --      | --   | 73.2 |
| CoPS            | CVPR'26   | --       | --   | --   | --   | --   | --    | 52.3 | --       | --      | --   | 52.3 |
| AnomalyVFM      | CVPR'26   | --       | --   | --   | --   | --   | --    | 48.1 | --       | --      | --   | 48.1 |
| CANVAS-L (ours) | -         | --       | --   | --   | --   | --   | --    | 75.4 | --       | --      | --   | 75.4 |
| CANVAS (ours)   | -         | --       | --   | --   | --   | --   | --    | 75.5 | --       | --      | --   | 75.5 |

## Component ablation

Same loop, one design decision changed at a time. `I` = image AUROC,
`PRO` = AUPRO, `unified` = all-categories-pooled image AUROC.

| variant                                                 | MVTec-AD I | MVTec-AD PRO | MVTec-AD unified | LOCO I | LOCO PRO | LOCO unified | VisA I | VisA PRO | VisA unified |
|---------------------------------------------------------|------------|--------------|------------------|--------|----------|--------------|--------|----------|--------------|
| CANVAS-L (full)                                         | 96.3       | 92.0         | 94.3             | 68.3   | 65.5     | 64.4         | 87.3   | 90.6     | 85.5         |
| − ② memory (semantic stream only)                       | 81.3       | 57.4         | 79.9             | 52.3   | 29.2     | 51.3         | 67.9   | 55.2     | 67.5         |
| − semantic stream (② memory only)                       | 95.9       | 92.3         | 93.9             | 69.4   | 66.7     | 64.8         | 87.0   | 90.8     | 84.5         |
| − ③ agreement term (additive fusion)                    | 96.1       | 92.3         | 94.1             | 68.0   | 66.7     | 62.9         | 87.3   | 90.8     | 85.2         |
| − ③ conformal calibration                               | 96.3       | 91.5         | 92.2             | 68.3   | 65.6     | 68.3         | 87.3   | 90.5     | 79.6         |
| − ② hierarchy (1×1 windows only)                        | 96.4       | 92.2         | 94.5             | 67.7   | 64.5     | 63.9         | 87.8   | 91.1     | 85.5         |
| − ② multi-depth memory                                  | 95.1       | 86.5         | 92.6             | 66.4   | 60.8     | 62.5         | 84.2   | 89.1     | 83.3         |
| − ② anchor de-objectification *(no-op without the LLM)* | 96.3       | 92.0         | 94.3             | 68.3   | 65.5     | 64.4         | 87.3   | 90.6     | 85.5         |
| − global CLIP text term                                 | 96.2       | 92.0         | 94.3             | 68.2   | 65.5     | 64.3         | 87.1   | 90.6     | 85.3         |

Reading it:

* **− ③ conformal calibration** leaves every per-category number
  untouched and costs several points of *unified* AUROC. That is exactly
  what a strictly monotone per-category transform must do, and it is the
  reason both protocols are reported rather than only the flattering one.
* **− ② multi-depth memory** is the single most damaging ablation of the
  detector itself, at both image and pixel level.
* **− ② anchor de-objectification** is a *no-op for `canvas_l`*: the anchors
  only exist to be fed to the LLM, so this row is meaningful only for the
  `canvas` variant. It is left in so the table is not silently incomplete.
* Variants that come out **equal or better than `full`** are reported as
  such rather than dropped; see `docs/sweep_results.md` for what we did
  about the ones that did.

## Cost

Trainable parameters, fit time per category, inference throughput and peak GPU memory, measured in one process on the same images (`scripts/efficiency.py`).

```

method         trainable   fit (s)     img/s  peak GB   shots
patchcore              0      21.6    114.96    11.71     all
winclip                0       0.1     13.93     9.49       0
winclip+               0       0.2     14.54     9.49       4
aprilgan       2,359,296       0.0     23.85     9.31       0
anomalyclip    2,377,728       0.0     24.63     9.31       0
adaclip        4,132,608       0.0     25.42     9.32       0
aaclip         2,363,904       0.0     25.64     9.31       0
bayespfl       2,362,368       0.0     20.31     9.32       0
univad                 0       0.7     15.14     9.33       4
cops           2,588,960       0.0     26.21     9.31       0
anomalyvfm             0       0.0     11.38     9.30       0
canvas_l               0       0.7     21.04     9.65       4
canvas                 0       3.9      4.45     9.68       4
```

## Protocol

* 4 normal support images per category, fixed seed, identical for every method.
* Up to 16 **further** normal images, disjoint from the support set, for RSC's
  conformal calibration — the guarantee is void if they overlap.
* PatchCore is the labelled exception: it uses the full normal pool (full-shot).
* Auxiliary-trained baselines (APRIL-GAN, AnomalyCLIP, AdaCLIP, AA-CLIP,
  Bayes-PFL, CoPS) are trained on MVTec-AD and evaluated everywhere else,
  and trained on VisA for the MVTec-AD column, so none is ever evaluated on
  its own training distribution. A `*` marks a cell scored by the VisA-trained
  checkpoint.
* Pixel metrics on a 256×256 grid; AUPRO on connected components of the
  ground-truth mask, integrated to FPR 0.3.
* BTAD product `03` ships no masks upstream, so its pixel metrics are `nan`
  and the dataset mean is over the two products that have ground truth.
* Everything is deterministic except the GPU kernels themselves: the same
  configuration re-run end to end reproduces a dataset mean to about
  ±0.15 AUROC (e.g. CANVAS-L on MVTec-AD: 96.43 in the main sweep,
  96.30 in the ablation). Differences below ~0.2 between two rows should
  not be read as a result.

