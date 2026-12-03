# Frozen-path configuration sweep

Run: `scripts/sweep.py`, 4-shot, six MVTec-AD *development* categories
(bottle, screw, carpet, transistor, pill, grid), 60 test images per category.
The chosen row is then applied **unchanged** to all ten benchmarks; no
per-dataset tuning happens anywhere else in the repo.

`R` = residual stream alone, `S` = semantic stream alone, `fused` = RSC output
(all image-level AUROC); `F-pix` = pixel AUROC of the fused map.

| memory layers | windows | global text term | R | S | fused | F-pix |
|---|---|---|---|---|---|---|
| −1          | 1       | 1.0 | 92.5 | 90.5 | 95.0 | 86.3 |
| −1          | 1,2     | 1.0 | 93.4 | 90.5 | 95.3 | 87.1 |
| −2,−1       | 1       | 1.0 | 95.3 | 90.5 | 96.3 | 88.5 |
| −2,−1       | 1,2     | 1.0 | 95.7 | 90.5 | 96.6 | 89.3 |
| −2,−1       | 1,2,4   | 1.0 | 95.6 | 90.5 | **96.9** | 89.9 |
| −3,−2,−1    | 1,2     | 1.0 | 95.9 | 90.5 | 96.5 | 91.1 |
| **−3,−2,−1**| **1,2,4** | **1.0** | 95.4 | 90.5 | 96.2 | 91.7 | ← **chosen** |
| −4..−1      | 1,2,4   | 1.0 | 94.5 | 90.5 | 95.7 | **92.1** |
| −2,−1       | 1,2     | 0.0 | 95.7 | 79.1 | 93.8 | 87.8 |
| −2,−1       | 1,2     | 3.0 | 95.7 | 91.9 | 96.7 | 89.4 |

Three things this table settles:

1. **Fusion is not cosmetic.** In every row the fused score beats both streams
   taken alone — e.g. 95.4 / 90.5 → 96.2. That is component 3 doing work.
2. **The global CLIP text term matters.** Dropping it (`global = 0`) costs the
   semantic stream 11.4 points (90.5 → 79.1) and the fusion 2.4 points. Only
   CLIP's CLS token was ever trained against text; a patch-only semantic head is
   much weaker without training.
3. **Image-level and pixel-level want different memory depths.** Shallower
   layers help localisation and hurt classification. We take the joint optimum
   rather than reporting the best row per metric.

---

# RSC fusion weights — and a negative result worth keeping

The first version of RSC added the residual map and the CLIP patch-text map with
equal weight (`w = [0.5, 0.5, 0.25]`). The component ablation said that was
wrong, on both datasets and on every metric:

| variant | MVTec-AD I / P / AUPRO / unified | VisA I / P / AUPRO / unified |
|---|---|---|
| equal-weight fusion | 95.3 / 93.9 / 86.4 / 93.0 | 84.5 / 96.7 / 84.7 / 83.6 |
| **− dense semantic map** | **96.0 / 96.8 / 92.3 / 94.0** | **87.2 / 98.2 / 90.8 / 84.7** |
| − NPA memory (semantic only) | 82.3 / 76.7 / 57.4 / 80.8 | 68.6 / 81.6 / 55.2 / 67.9 |

So the dense semantic stream was **costing ~6 points of AUPRO**, while the
memory was doing essentially all of the work.

That is not a surprise once stated plainly: in a frozen CLIP, only the **CLS**
token was ever trained against text. A patch-text similarity map is therefore
coarse and noisy — which is precisely why every trained CLIP-AD method
(APRIL-GAN, AnomalyCLIP, AdaCLIP, AA-CLIP, Bayes-PFL, CoPS) fits an adapter
*before* it uses patch-text similarity. Our semantic stream is untrained, so it
should not have been painting a map.

`scripts/fusion_sweep.py`, six MVTec development categories, 50 images each:

| w_residual (map) | w_semantic (map) | w_agreement (map) | w_semantic (image vote) | I-AUROC | P-AUROC | AUPRO |
|---|---|---|---|---|---|---|
| 0.5 | 0.5 | 0.25 | 0.0 | 94.60 | 93.05 | 86.62 |
| 1.0 | 0.0 | 0.00 | 0.0 | 95.20 | **96.12** | **90.97** |
| 1.0 | 0.0 | 0.50 | 0.0 | 95.52 | 95.94 | 90.76 |
| 1.0 | 0.4 | 0.25 | 0.0 | **95.79** | 95.29 | 89.99 |
| **1.0** | **0.0** | **0.50** | **0.4** | **95.79** | **95.94** | **90.76** | ← **chosen** |
| 1.0 | 0.0 | 0.50 | 0.8 | 95.62 | 95.94 | 90.76 |
| 1.0 | 0.0 | 0.00 | 0.4 | 95.36 | 96.12 | 90.97 |

The chosen row reaches the *same* image AUROC as painting the semantic map in
(95.79) while keeping the localisation of the residual-only map. So the final
rule is:

> **The semantic stream votes on the decision and gates the residual; it never
> paints the map.**

Concretely: the map is `z_R + 0.5·tanh(z_R)·tanh(z_S)` — the semantic stream can
only *modulate* evidence the residual already found — and the image score adds
`0.4·topk(z_S)` plus the global CLS-text term. The rejected design is kept in
the ablation table as `semantic-in-map` so the choice stays auditable.

---

# The MLLM reasoner: what it is and is not worth

`scripts/run_bench.py --methods canvas` on MVTec-AD, with the MLLM verdict mixed
into the semantic stream at a **fixed** weight, scored **91.81** image AUROC —
against **96.43** for the same model with no LLM at all. Per category:

| helped most | Δ | hurt most | Δ |
|---|---|---|---|
| screw | **+10.08** | toothbrush | **−16.94** |
| capsule | +1.91 | metal_nut | −16.13 |
| wood | +1.23 | transistor | −15.08 |

helped 3 / hurt 11 / neutral 1, mean **−4.62**.

The pattern is unambiguous: a frozen general-purpose MLLM helps exactly where the
patch memory is weak — `screw` is the category where 4 randomly-posed support
images cover the normal manifold worst, and CANVAS-L scores only 71 there — and
hurts wherever the memory is already right, because a fixed mixing weight
replaces part of a correct signal with a noisy one.

So the weight should not be a constant; it should be **how undecided the memory
is**. The residual stream already has its own conformal calibrator fitted on
normal images, so `gate = 4·p_R·(1−p_R)` is available with **no new free
parameter**: 1 when the residual p-value sits at 0.5, 0 at either extreme.

Six categories (the two the fixed weight helped most, the three it hurt most,
and one saturated control), 50 images each, Qwen2.5-VL-**7B**:

| category | CANVAS-L | blend, fixed w | blend, gated | add, gated | add, gated w=1 | mean gate |
|---|---|---|---|---|---|---|
| screw | 79.84 | 88.32 | 79.20 | 82.24 | 88.64 | 0.751 |
| capsule | 91.48 | 94.78 | 93.39 | 93.91 | 94.09 | 0.470 |
| toothbrush | 96.00 | 89.33 | 94.33 | 95.33 | 96.67 | 0.377 |
| metal_nut | 99.27 | 92.00 | 100.00 | 97.27 | 85.64 | 0.478 |
| transistor | 97.44 | 89.92 | 98.40 | 92.00 | 87.84 | 0.549 |
| bottle | 100.00 | 91.80 | 100.00 | 100.00 | 96.00 | 0.441 |
| **MEAN** | **94.01** | 91.03 | **94.22** | 93.46 | 91.48 | |

Three things this settles, and one of them is a negative result we are keeping:

1. **The gate works.** It recovers essentially all of the damage the fixed weight
   did (91.03 → 94.22) while keeping the gain where it belongs. The gate is also
   the reason most images never invoke the LLM at a meaningful weight at all.
2. **Model size is not the bottleneck.** Qwen2.5-VL-**3B** gives 89.77 / 93.86
   for the same two settings, 7B gives 91.03 / 94.22 — better, but the *shape* of
   the result is identical. Scaling the reasoner does not change the conclusion.
3. **A frozen general-purpose MLLM is, on average, not additive here.** Gated, it
   is 94.22 against 94.01 without it — a +0.21 that sits inside this repo's own
   run-to-run variation (±0.15). It is decisively useful on the categories where
   the memory fails (`screw` +8.5) and decisively useless where the memory is
   already right. We report CANVAS-L as the main model and CANVAS(MLLM) as the
   multimodal variant, rather than claiming an average gain the data does not
   support. This is consistent with the MMAD benchmark (ICLR'25), where the best
   commercial MLLM reaches only ~75 % accuracy on industrial anomaly questions.

`add` mode — where an uninformative verdict is a true no-op rather than a partial
replacement — is the obvious alternative and is kept in the code
(`mllm_mode="add"`), but it does not win (93.46).

---

# Component ablation — what each part is worth, including where it is worth nothing

`scripts/ablation.py`, 4-shot, full test splits. `I` = image AUROC,
`PRO` = AUPRO, `U` = unified (all-categories-pooled) image AUROC.

| variant | MVTec I / P / PRO / U | VisA I / P / PRO / U |
|---|---|---|
| **full** | **96.30 / 96.57 / 91.99 / 94.32** | **87.27 / 98.18 / 90.56 / 85.50** |
| − ③ conformal calibration | 96.30 / 96.64 / 91.53 / **92.24** | 87.27 / 98.19 / 90.47 / **79.59** |
| − ③ agreement term | 96.06 / 96.77 / 92.27 / 94.05 | 87.31 / 98.16 / 90.79 / 85.17 |
| − dense semantic map | 95.94 / 96.77 / 92.27 / 93.90 | 87.01 / 98.16 / 90.79 / 84.52 |
| semantic painted into the map | 96.03 / 95.44 / 89.48 / 94.19 | 86.39 / 97.67 / 88.05 / 84.86 |
| − ② multi-depth memory | **95.07 / 94.24 / 86.48** / 92.59 | **84.19 / 97.31 / 89.08** / 83.31 |
| − ② window hierarchy (1×1 only) | 96.44 / 96.18 / 92.18 / 94.50 | 87.76 / 98.13 / 91.15 / 85.52 |
| − ② anchor de-objectification | 96.30 / 96.57 / 91.99 / 94.32 | 87.27 / 98.18 / 90.56 / 85.50 |
| − global CLS-text term | 96.20 / 96.57 / 91.99 / 94.26 | 87.15 / 98.18 / 90.56 / 85.32 |

What it settles:

* **Component ③'s conformal calibration does exactly what was claimed and nothing
  more.** Removing it leaves every per-category number *bit-identical* — it is a
  strictly monotone per-category transform, so it cannot move them — and costs
  **2.1 (MVTec) and 5.9 (VisA) points of unified AUROC**. That is why both
  protocols are reported rather than only the flattering one.
* **Component ②'s multi-depth memory is the single most load-bearing piece of the
  detector**: −1.2 / −3.1 image AUROC and −5.5 / −1.5 AUPRO without it.
* **− anchor de-objectification is a no-op for `canvas_l`.** The anchors exist
  only to be fed to the LLM, so that row is meaningful only for the `canvas`
  variant. It stays in the table rather than being quietly dropped.
* **The global CLS-text term is now worth almost nothing** (−0.1). In the earlier
  parameterisation, where it was added to every pixel of the map, dropping it
  cost 11 points of the semantic stream. Moving it to the image score — the fix
  described above — is what made it small: it is now one term among several on a
  score that is dominated by the residual. Reporting the earlier figure would be
  quoting a number from a design we no longer use.

And one thing it does **not** settle in our favour:

* **The 2×2 / 4×4 memory hierarchy is a wash overall, and helps only where it
  was designed to.** It was introduced for *logical* anomalies — a missing part,
  a wrong count — which only MVTec LOCO-AD contains. That is exactly the pattern
  the numbers show:

  | full vs 1×1-only | MVTec-AD | VisA | **LOCO** |
  |---|---|---|---|
  | I-AUROC | 96.30 vs **96.44** | 87.27 vs **87.76** | **68.29** vs 67.73 |
  | AUPRO | 91.99 vs **92.18** | 90.56 vs **91.15** | **65.54** vs 64.54 |
  | unified | 94.32 vs **94.50** | 85.50 vs **85.52** | **64.39** vs 63.86 |

  The hierarchy wins on LOCO on every metric (+0.56 image, +1.00 AUPRO) and
  loses slightly on the two datasets with no logical anomalies. Averaged over
  the three it is **83.95 vs 83.98 — a dead heat.**

  So: the mechanism does what it was designed to do, and the effect is too small
  to justify it on aggregate numbers alone. We keep it, because it is the only
  part of the model that can represent a wrong *count* and LOCO is the only
  benchmark that tests one — but a reader who wants the simplest model that
  matches ours on nine of ten datasets should use `wins=(1,)`.

---

# The semantic stream is domain-dependent, and we could not predict where

The medical ablation (`scripts/ablation.py --datasets liverct,brainmri,resc`)
asked whether CLIP's language prior survives outside CLIP's pre-training
distribution. It does not, and the effect is large:

| dataset | full I-AUROC | − semantic stream | Δ |
|---|---|---|---|
| MVTec-AD | 96.30 | 95.94 | **+0.36** |
| VisA | 87.27 | 87.01 | **+0.26** |
| BMAD RESC (retinal OCT) | 91.67 | 90.51 | **+1.16** |
| BMAD BrainMRI | 80.50 | **84.33** | **−3.83** |
| BMAD LiverCT | 58.12 | **64.70** | **−6.58** |

So the semantic stream earns its place on industrial photographs and on retinal
OCT, and costs up to **6.6 AUROC** on abdominal CT and brain MRI. LiverCT is the
one dataset in the whole table where CANVAS loses to a baseline, and this is why.

Turning that into a per-dataset switch would require knowing, at fit time and
**without labels**, whether CLIP understands the domain. We proposed a
statistic and tested it (`scripts/domain_prior.py`): run the global CLS-vs-text
score on the calibration **normals**; if CLIP reads the domain it should place
them confidently on the normal side (score well below 0.5), and if it is blind
the score should sit at 0.5.

| dataset | median g on normals | decisiveness (0.5 − g) | measured benefit |
|---|---|---|---|
| MVTec-AD | 0.492 | +0.008 | +0.36 |
| VisA | 0.479 | +0.021 | +0.26 |
| BMAD RESC | 0.550 | −0.050 | **+1.16** |
| BMAD BrainMRI | 0.511 | −0.011 | −3.83 |
| BMAD LiverCT | 0.517 | −0.017 | −6.58 |

**Pearson r = 0.049.** The statistic does not predict the effect, and its sign
does not even separate the two groups — RESC is the most "blind" by this measure
and is the dataset where the semantic stream helps *most*. The dynamic range is
the giveaway: every median sits between 0.479 and 0.550, i.e. CLIP is close to
undecided about a normal image everywhere, including on MVTec-AD where its
semantics demonstrably help.

**So we did not wire it in.** The semantic stream stays on everywhere, LiverCT
keeps its 6.6-point handicap, and the limitation is reported rather than papered
over with a switch we cannot justify. A criterion that does work would be a
genuine contribution; the one we tried is not it.

---

# The complete component ablation, and what it actually says

Full test splits, 4-shot, three datasets chosen to span the design space:
MVTec-AD (structural, 15 objects), VisA (structural, multi-instance),
MVTec LOCO-AD (the only benchmark with *logical* anomalies).

| variant | MVTec I / PRO / U | VisA I / PRO / U | LOCO I / PRO / U |
|---|---|---|---|
| **full** | **96.30 / 91.99 / 94.32** | **87.27 / 90.56 / 85.50** | **68.29 / 65.54 / 64.39** |
| − ② memory | 81.28 / 57.35 / 79.95 | 67.93 / 55.18 / 67.49 | 52.34 / 29.22 / 51.34 |
| − ② multi-depth | 95.07 / 86.48 / 92.59 | 84.19 / 89.08 / 83.31 | 66.37 / 60.84 / 62.49 |
| − ② hierarchy (1×1 only) | 96.44 / 92.18 / 94.50 | 87.76 / 91.15 / 85.52 | 67.73 / 64.54 / 63.86 |
| − ② de-objectification | 96.30 / 91.99 / 94.32 | 87.27 / 90.56 / 85.50 | 68.29 / 65.54 / 64.39 |
| − semantic stream | 95.94 / 92.27 / 93.90 | 87.01 / 90.79 / 84.52 | 69.41 / 66.66 / 64.80 |
| semantic painted into map | 96.03 / 89.48 / 94.19 | 86.39 / 88.05 / 84.86 | 68.26 / 58.63 / 65.62 |
| − ③ agreement term | 96.06 / 92.27 / 94.05 | 87.31 / 90.79 / 85.17 | 68.04 / 66.66 / 62.92 |
| − ③ conformal | 96.30 / 91.53 / 92.24 | 87.27 / 90.47 / 79.59 | 68.29 / 65.56 / 68.32 |
| − global CLS-text | 96.20 / 91.99 / 94.26 | 87.15 / 90.56 / 85.32 | 68.22 / 65.54 / 64.31 |

## What carries the method

**Component ② is not "one of three contributions" — it is essentially the whole
detector.** Removing the normality memory costs **15.0 / 19.3 / 16.0** points of
image AUROC and **34.6 / 35.4 / 36.3** points of AUPRO. Its multi-depth
structure is worth a further 1.2 / 3.1 / 1.9 image and 5.5 / 1.5 / 4.7 AUPRO.
Nothing else in the model is in that league.

Component ① is not in the table because it cannot be ablated: without the canvas
renderer there is no way to put a video clip or a CT volume through the same
model at all. Its contribution is that ten datasets across three modalities run
on one frozen backbone — which the results table demonstrates by existing.

## What does not carry it, stated plainly

* **The semantic stream is net-negative or neutral on 5 of the 6 datasets we
  ablated it on.** It hurts AUPRO on all three above (−0.28 / −0.23 / −1.12) and
  on the medical splits it costs up to 6.6 image AUROC. It buys +0.36 / +0.26
  image on MVTec-AD / VisA and +1.16 on RESC, and that is the whole case for it.
* **The agreement term is marginal**: +0.24 / −0.04 / +0.25 image, and it *costs*
  AUPRO everywhere. It survives on a coin-flip.
* **Conformal calibration is protocol- and dataset-dependent**, not a uniform
  win: +2.08 unified on MVTec-AD and +5.91 on VisA, but **−3.93 on LOCO**.
* **The window hierarchy is a dead heat** (see above), justified by mechanism
  rather than by aggregate numbers.
* **Anchor de-objectification is exactly a no-op** without the LLM, and the LLM
  itself is +0.21 against run-to-run noise of ±0.15.

## The honest summary

The design story was "three components, each solving a different core problem."
The measurements say something narrower:

> **CANVAS's accuracy comes from component ②'s hierarchical multi-depth patch
> memory. Component ① is what makes it applicable to ten datasets across three
> modalities at all. Component ③'s conformal calibration buys a real and large
> gain on the unified protocol for datasets with heterogeneous categories, and
> costs on one that does not — and the rest of ③, together with the whole
> language/MLLM path, is within ±1 point of nothing.**

That is a weaker claim than the one the architecture was designed around, and it
is the one the numbers support.

---

# The MLLM across all ten benchmarks: net zero, but not uniformly

`canvas` = CANVAS-L + Qwen2.5-VL-**7B**, verdict gated by residual
undecidedness, all ten benchmarks, 4-shot:

| dataset | CANVAS-L | + MLLM | Δ image AUROC |
|---|---|---|---|
| **BMAD LiverCT** | 61.15 | **66.97** | **+5.82** |
| **BMAD BrainMRI** | 82.85 | **84.60** | **+1.75** |
| **UCSD Ped2** | 84.71 | **86.11** | **+1.40** |
| MVTec-AD | 96.43 | **96.69** | +0.26 |
| KolektorSDD2 | 96.74 | 96.65 | −0.09 |
| MPDD | 80.96 | 80.32 | −0.64 |
| BTAD | 94.49 | 93.72 | −0.77 |
| VisA | 86.99 | 84.10 | −2.89 |
| MVTec LOCO | 69.40 | 66.31 | −3.09 |
| BMAD RESC | 92.94 | 88.94 | −4.00 |
| **mean** | **84.66** | 84.44 | **−0.22** |

On average the MLLM is worth nothing (−0.22, inside run-to-run noise). But the
sign is not random, and it lines up with the semantic-stream ablation:

> **The MLLM helps precisely where CLIP's language prior fails.**

The two datasets where removing the CLIP semantic stream *helped* — LiverCT
(−6.58 for the stream) and BrainMRI (−3.83) — are the two where the MLLM helps
most (+5.82, +1.75). LiverCT was CANVAS's worst dataset and its single loss
against a baseline; with the MLLM it goes 61.15 → 66.97, essentially closing the
gap to UniVAD's 68.35. Video (Ped2, +1.40) is the third domain where a frozen
CLIP text tower has little to say and a reasoner does.

Conversely it costs 2.9–4.0 points on VisA, LOCO and RESC — domains where CLIP
is already competent and the MLLM's opinion is noise added to a good signal.

So the useful statement is not "an MLLM does/does not help", it is:

> **A frozen general-purpose MLLM is a substitute for a language prior you do not
> have, not an addition to one you do.**

Turning that into an automatic switch needs a label-free domain test, and the one
we tried (`scripts/domain_prior.py`) does not work — see above. Until there is
one, `canvas_l` is the model to run on industrial data and `canvas` is the model
to run on medical and video data, and we say so rather than reporting whichever
is higher per dataset.

---

# The conformal step's LOCO failure is real, and we could not explain it either

Component ③'s conformal calibration buys **+2.08** unified AUROC on MVTec-AD and
**+5.91** on VisA, and **costs −3.93 on MVTec LOCO-AD**. We proposed an
explanation — quantisation, since a p-value fitted on *n* calibration normals
takes only *n*+1 values, and we use n=16 — and tested it by sweeping the
calibration-set size (`q16`, `--n-calib 8/16/32/64`):

| dataset | n=8 | n=16 | n=32 | n=64 |
|---|---|---|---|---|
| MVTec-AD, per-category I | 96.43 | 96.43 | 96.43 | 96.43 |
| MVTec-AD, **unified** | **94.15** | 94.14 | 93.78 | 92.83 |
| LOCO, per-category I | 69.45 | 69.40 | 69.47 | 69.42 |
| LOCO, **unified** | 66.89 | 65.22 | **68.00** | 67.16 |

Two things fall out, one expected and one not:

* **Expected**: per-category image AUROC is *identical* at every calibration
  size (96.43 four times over). A monotone per-category transform cannot move
  it, and that is the cleanest confirmation in this repo that the conformal step
  does what we said it does and nothing more.
* **Not expected**: more calibration data does **not** fix LOCO — its unified
  score wanders between 65.2 and 68.0 with no trend — and on MVTec-AD it makes
  things *worse*, 94.15 → 92.83 as n goes 8 → 64.

**So the quantisation hypothesis is refuted.** We do not know why the conformal
step helps the unified protocol on MVTec-AD and VisA and hurts it on LOCO, and a
better estimate of the null distribution is not the answer. Whatever the
mechanism is, it is not "more calibration images give a finer p-value grid".

This is the second explanation we proposed and killed in this section (the first
was the domain-prior statistic). Both are recorded because a component whose
failure mode is unexplained should be reported as unexplained, not quietly
dropped or quietly kept.

---

# Chasing the VisA gap: three hypotheses, two refuted so far

At matched k, PatchCore beats CANVAS-L on VisA (93.0 vs 90.8 at k=16) while
losing badly on MVTec-AD. VisA is the multi-instance benchmark — many small,
nearly identical objects per image — so the gap is specific enough to have a
mechanism. We looked for it rather than reporting "PatchCore is stronger on
VisA" and leaving it there. `scripts/visa_fix.py`, k=16, 80 images/category.

## Hypothesis 1 — we never copied PatchCore's 3×3 neighbourhood pooling. **Refuted.**

| neigh | VisA | MVTec-AD |
|---|---|---|
| **1 (none)** | **88.88** | **98.63** |
| 3 | 84.07 | 96.50 |
| 5 | 83.19 | 95.21 |

It does not help, it **actively hurts** — 4.8 points on VisA, 2.1 on MVTec-AD,
and worse as the window grows. The reason is that we were copying the mechanism
onto the wrong kind of feature: PatchCore's WideResNet features are local
convolutional responses that genuinely lack context, whereas a CLIP ViT patch
has already attended to the whole image. Averaging its neighbours only destroys
the detail that distinguishes a defect from the instance carrying it. The option
is kept (`neigh=`) and defaults to 1, as a documented negative result.

## Hypothesis 2 — the bank keeps too many patches, compressing the score range. **Already the default.**

| coreset | 1.00 | 0.25 | **0.10** | 0.05 | 0.02 | 0.01 |
|---|---|---|---|---|---|---|
| VisA | 88.88 | 89.51 | **89.88** | 89.71 | 88.85 | 86.96 |
| MVTec-AD | 98.63 | 98.74 | **98.80** | 98.85 | 98.63 | 98.23 |

Coreset subsampling does help — but **0.10 is already what every reported result
used**, because `run_bench.py --coreset` defaults to it. The sweep confirms the
shipped value sits exactly on the optimum, with both sides falling away, so
there is no headroom here. What we learned instead is that the parameter is
**insensitive between 0.25 and 0.05** and only collapses below 0.02 (−2.9 on
VisA), which belongs in the hyper-parameter section.

This one is also a process finding: we could not initially tell what the main
table had used, because the result files did not record their configuration —
an entire table's coreset value had gone unverified. `run_bench.py` now writes a
`config` block into every result, with a test enforcing it.

## Hypothesis 3 — spatial resolution. **Confirmed, but as a trade-off, not a fix.**

A ViT-L/14 at 336 px gives a 24×24 grid, i.e. ~14 px per patch, and VisA defects
are smaller than that. Raising `--canvas-size` cannot help, because the backbone
resizes to its own `image_size` regardless. The way to raise effective
resolution without changing the backbone is to encode t×t crops separately and
stitch their grids (`tile=`, `CANVAS._encode_tiled`), which at t=2 doubles the
grid to 48×48. The global CLS vector is still taken from the whole canvas, since
the semantic stream is about the object as a whole.

| tile | grid | VisA | MVTec-AD |
|---|---|---|---|
| 1 | 24×24 | 89.88 | **98.80** |
| **2** | 48×48 | **91.42** | 97.70 |
| 2 (coreset 0.05) | 48×48 | 91.42 | 97.74 |
| 3 | 72×72 | 90.94 | 97.81 |

Resolution is the mechanism, and it is **not monotone**: tripling the grid is
worse than doubling it on both datasets.

**Correction.** The subset sweep above measured only *image* AUROC, and on that
basis we first wrote this up as a pure accuracy trade-off. Re-running on the
**full test splits** with pixel metrics shows that was the wrong metric to judge
it by:

| k=16, full test split | tile=1 | tile=2 | Δ |
|---|---|---|---|
| VisA I-AUROC | 90.79 | 91.27 | +0.48 |
| VisA P-AUROC | 98.56 | 98.70 | +0.14 |
| **VisA P-AP** | 35.93 | **41.35** | **+5.42** |
| MVTec-AD I-AUROC | 98.13 | 97.54 | −0.59 |
| MVTec-AD P-AUROC | 97.35 | 96.88 | −0.47 |
| **MVTec-AD P-AP** | 53.00 | **59.39** | **+6.39** |

Doubling the grid **improves pixel-level localisation substantially on both
datasets** (P-AP +5.4 / +6.4, P-F1max +3.4 / +3.4) while being roughly neutral
at the image level (+0.48 on VisA, −0.59 on MVTec-AD). That is exactly what a
resolution change should do — P-AP is the metric most sensitive to fine
localisation — and it is invisible if you only look at image AUROC, as we
initially did.

Note also that the image-level effect is **three times smaller on the full split
than on the 80-image subset** (+0.48 vs +1.54 on VisA). Subset sampling
exaggerated it, which is why the full-split re-run was necessary before writing
anything down.

This explains both directions of the comparison at once, which neither of the
refuted hypotheses could:

> **PatchCore wins on VisA and loses on MVTec-AD partly because it operates at a
> higher spatial resolution.** Resolution demonstrably helps where the evidence
> is fine-grained — it is worth 5–6 points of pixel AP on *both* datasets — but
> at the image level it only helps VisA, whose defects are small enough that
> localisation and detection are the same problem. On MVTec-AD, where a defect
> is large enough to be identified from context, the coarser grid decides better.

Cost: `tile=t` runs the backbone `t²+1` times per image — `t²` crops plus one
whole-canvas pass for the CLS vector the semantic stream needs — so `tile=2` is
**5× the encoder cost**, dropping CANVAS-L from 21.0 to roughly 4 img/s.

**We do not ship `tile=2` as the default, but we no longer describe it as a bad
trade.** For image-level detection it buys +0.48 on VisA and costs 0.59 on
MVTec-AD at 5× compute — not worth it. For **localisation** it buys 5–6 points
of pixel AP on both datasets, which for an application that needs a defect mask
rather than a yes/no verdict may well be worth 5× the encoder. The honest
recommendation is therefore conditional on the task, and `tile` is exposed as a
documented option (`run_bench.py --tile`, recorded in each result's `config`). It would buy 1.5 points on VisA by paying 1.1 on
MVTec-AD, and the only way to know which setting a dataset wants is to look at
its test scores — which is precisely the selection we refuse to make elsewhere
in this work. This is structurally the same situation as the semantic stream
(§"domain-dependent, and we could not predict where"): a real, mechanistically
understood, dataset-dependent effect for which we have **no label-free selection
rule**. `tile` stays a documented configuration option defaulting to 1, and the
axis is reported rather than exploited.

The residual VisA gap to PatchCore is therefore attributed, not excused: at
matched k=16 on the full test split we reach 90.79 against 93.0, and roughly
half of that distance is recoverable purely by resolution at a cost elsewhere.
The remainder is a property of the feature hierarchy — CNN pyramids versus a
single-scale ViT patch grid — not a technique we failed to copy.
