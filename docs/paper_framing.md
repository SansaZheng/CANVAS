# What this work can actually claim, and how the paper should be framed

Written after the full experimental programme, including the reviewer-driven
studies in `reviewer_experiments.md`. It exists because the framing the system
was *designed* around does not survive the system's own ablations, and shipping
that framing would earn a fast rejection.

## The framing that fails

> *"A multimodal-LLM anomaly detector with three components, each solving a
> different core problem."*

Its own ablation contradicts every load-bearing word:

| claim in the framing | measurement |
|---|---|
| the MLLM is the method | **−0.22** image AUROC averaged over ten datasets — inside run-to-run noise (±0.15) |
| the semantic stream contributes | net-negative or neutral on **5 of the 6** datasets it was ablated on; costs AUPRO everywhere |
| ③ is a uniform win | conformal calibration: **+2.08 / +5.91** unified on MVTec-AD / VisA, **−3.93** on LOCO |
| three roughly equal components | removing ② costs **15–19** image AUROC and **35** AUPRO; nothing else is within an order of magnitude |

A reviewer needs one sentence: *"the method is named for a component your
ablation shows contributes zero, and the component that does the work is a
multi-depth patch memory, which is PatchCore/WinCLIP territory."* There is no
good answer to that.

Three further liabilities under this framing:

* We **cannot reproduce UniVAD's published numbers** (93.3 vs 97.8 on MVTec-AD),
  and the SAM experiment *refuted our own explanation* for the gap. Against
  published figures CANVAS-L **loses** at image level on MVTec-AD and VisA.
* With a **matched 20-normal budget**, PatchCore wins outright on VisA
  (93.9 vs 87.0).
* On LOCO the few-shot methods are **statistically indistinguishable**.

Accuracy is therefore *competitive*, not state of the art, and a paper whose
only claim is accuracy has nothing left.

## The framing that holds

> **Anomaly scores are only meaningful inside the category they were computed
> for. CANVAS makes them comparable across categories, datasets and modalities,
> with a finite-sample false-alarm guarantee — and we introduce the protocol
> that measures this.**

This is a real, unaddressed problem: an inspection line cannot use a detector
whose threshold must be re-derived per product, and no published AD paper
reports a score population pooled across datasets.

The evidence is already collected and it is unusually clean:

1. **A new evaluation axis.** Cross-dataset unified AUROC — all 14,793 test
   images of ten benchmarks in one score population. Not previously reported.
2. **A decisive result on it.** CANVAS-L **82.78**, above full-shot PatchCore
   (79.16), UniVAD (76.19), WinCLIP+ (71.14).
3. **Attribution that cannot be argued with.** Methods without a calibration
   step have `raw == calibrated` by construction; CANVAS-L's **+13.59** is
   therefore attributable to the conformal transform alone. *Without it,
   CANVAS-L scores 69.19 and ranks last.* The component is not decorative — it
   is the difference between first and last place on this axis.
4. **A usable operating point, with its honest limit.** Realised FPR ≤ α at
   α = 0.10; and α is bounded below by 1/(n+1), so α = 0.01 needs ≥ 99
   calibration normals. Both reported.
5. **Not a feature dividend.** With DINOv2 — *no text tower at all* — CANVAS-L
   scores **96.40** on MVTec-AD against CLIP's 96.43. The result comes from the
   framework, not from CLIP's language pre-training.
6. **Statistical hygiene above the field's norm.** 5 seeds, paired Wilcoxon over
   (category, seed) cells, budget-matched baselines, shot-scaling curves,
   backbone sweep, and every negative result kept.

Under this framing accuracy only needs to be competitive — which it is — and the
contribution is the calibration and the protocol.

## What must change before submission

| item | why | cost |
|---|---|---|
| ~~Train the `AnchorProjector`~~ **DONE** | trained under the auxiliary protocol (7.24 M params, BCE on the LLM's Yes/No logits). Mean moves **−0.22 → −0.16**, still inside noise. The negative result is now clean rather than confounded, so: **delete "multimodal LLM" from the title**, keep the MLLM as a conditional recommendation (medical/video, **+6.3 on LiverCT**) and a documented negative | done, §7 of `reviewer_experiments.md` |
| **Retitle and restructure** | lead with calibration and the cross-dataset protocol; demote the three-component story to architecture description | writing |
| **Exchangeability analysis** | conformal validity assumes exchangeability, which plainly fails *across* datasets. The cross-dataset result works empirically; the paper needs to say why, and when it would not | theory section |
| **UniVAD gap** | either close it or keep both columns (`our impl.` and published) with the discrepancy stated in the text, as `baselines.md` now does | writing, or more engineering |
| **Report LOCO as a tie** | the single-seed ordering was noise | writing |

## What should be cut

* **"Multimodal LLM" from the title.** The trained projector did not change the
  verdict (−0.16 vs −0.22), so this is settled by experiment, not by guess.
* Any claim of beating UniVAD, until it is beaten as published.
* The three-equal-components diagram, which the ablation does not support.
