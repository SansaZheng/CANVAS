# Why pooling across datasets is valid, and what it needs

The empirical result — pooling 14,793 images from ten benchmarks into one
ranking and getting a meaningful AUROC — looked like it needed cross-dataset
exchangeability, which plainly does not hold. It does not. The guarantee needs
**only within-category exchangeability**, and this section says why.

## Setup

Categories `k = 1..K` (a category is one object class of one benchmark; the ten
datasets contribute 45 categories in total). For category `k` we hold `n`
calibration images known to be normal, with scores `s_1..s_n`, and define for a
query of score `s`

    p_k(s) = (1 + #{ i : s_i ≥ s }) / (n + 1),        s̃ = 1 − p_k(s).

**Assumption A (within-category exchangeability).** For each `k`, the `n`
calibration scores and the score of a future *normal* query from `k` are
exchangeable. This is the standard assumption few-shot AD already makes: the
support/calibration images and the normal test images come from the same
production run. **Nothing is assumed across categories.**

## Lemma 1 (uniformity, standard)

Under Assumption A, for a normal query from category `k` the rank of its score
among the `n+1` scores is uniform, hence

    p_k ~ Uniform{ 1/(n+1), 2/(n+1), …, 1 } .

The point that matters here is not that `p_k` is uniform, but that **the law is
the same for every `k`** — it depends on `n` alone, not on the category, not on
the detector, not on the score scale. Write it `U_n`.

## Theorem 1 (pooled AUROC decomposes)

Pool the test items of all categories. Let `q_j` be the share of pooled
*anomalies* coming from category `j`, and `r_k` the share of pooled *normals*
from category `k`. Then, with equal calibration sizes `n_k ≡ n`,

    AUROC_pooled  =  Σ_j q_j · AUROC_j ,

the **anomaly-weighted mean of the per-category AUROCs** — with no assumption
relating different categories.

*Proof.* Expanding over category pairs,

    AUROC_pooled = Σ_j Σ_k q_j r_k · P( s̃_A^(j) > s̃_N^(k) )   (+ ½·ties)

By Lemma 1, `s̃_N^(k) = 1 − p_k` has law `1 − U_n` for **every** `k`, so the
inner probability does not depend on `k` and equals `P( s̃_A^(j) > 1 − U_n )`.
That is the same quantity as the within-category comparison in `j`, i.e.
`AUROC_j`. Since `Σ_k r_k = 1`, the double sum collapses to `Σ_j q_j AUROC_j`. ∎

**What the theorem is really saying.** Calibration removes the only thing that
made cross-category comparison meaningless — the category-dependent scale of the
normal score distribution. Once every category's normals are pushed onto the
*same* law, an anomaly from category `j` is compared against a normal from
category `k` on exactly the terms it would be compared against a normal from its
own category. Cross-category exchangeability is not needed because the
calibration has already made the normals exchangeable *by construction*.

## Corollary 2 (what fails without calibration)

For raw scores the law of `s_N^(k)` depends on `k`. Writing `F_k` for the
category-`k` normal-score CDF and `F̄ = Σ_k r_k F_k` for the pooled one,

    AUROC_pooled = Σ_j q_j · E[ F̄( s_A^(j) ) ]      whereas
    Σ_j q_j AUROC_j = Σ_j q_j · E[ F_j( s_A^(j) ) ] ,

so the discrepancy is governed by how far each `F_j` sits from the pooled `F̄`.
It is bounded by `max_j ‖F_j − F̄‖_∞` and is **not** small in general: it is
exactly the "a 0.7 means different things on two products" failure, now written
as a quantity.

## Numerical check

`scripts/theorem_check.py`, on the measured per-sample scores of all 45
categories:

| method | pooled AUROC | Theorem 1 prediction | \|gap\| |
|---|---|---|---|
| **CANVAS-L, calibrated** | 82.78 | 83.40 | **0.62** |
| **CANVAS-L, raw (same detector)** | 69.19 | 83.40 | **14.21** |
| PatchCore (uncalibrated) | 79.16 | 80.18 | 1.02 |
| UniVAD (uncalibrated) | 76.19 | 79.29 | 3.10 |
| WinCLIP+ (uncalibrated) | 71.14 | 80.66 | 9.52 |

The identity holds to **0.62 points** for the calibrated scores and fails by
**14.21** for the raw scores of the *same* detector on the *same* images — which
is the cleanest available demonstration that calibration, and nothing else, is
what makes the pooling legitimate. Removing the tie-breaker (next section)
tightens the calibrated gap to **0.13**.

The uncalibrated baselines interpolate exactly as Corollary 2 predicts:
PatchCore's raw score is a nearest-neighbour distance in a fixed feature space
and is therefore already nearly commensurable across categories (gap 1.02),
whereas WinCLIP+'s text-similarity logits are strongly category-dependent
(gap 9.52).

## The residual gap: a prediction we made and had to withdraw

Theorem 1 is exact for continuous scores and equal `n`. We attributed the
measured residual to two finite-sample effects — discretisation of `U_n` and the
category-dependent tie-breaker — and predicted **both should decay like 1/n**.
`scripts/theorem_convergence.py` sweeps `n ∈ {4,8,16,32,64}` over all 45
categories of nine benchmarks (Ped2 excluded: 16 training clips in total cannot
supply `n > 12`). The tie-breaker is `1e-6` while the atom spacing is
`1/(n+1) ≥ 1/65`, so rounding a score back onto the atom grid recovers the exact
p-value and separates the two effects:

| n | gap (as shipped) | gap (tie-free) | gap_tf × n |
|---|---|---|---|
| 4 | 0.35 | 2.35 | 9.4 |
| 8 | 0.91 | 3.81 | 30.5 |
| **16** | **0.57** | **0.13** | 2.1 |
| **32** | **0.16** | **0.09** | 2.7 |
| **64** | **0.32** | **0.21** | 13.5 |

**The 1/n prediction is not supported and we withdraw it.** `gap_tf × n` should
be constant if the decay were `1/n`; it ranges over 2.1–30.5. The fitted
log-log slope of −1.24 is an artefact of the `n ≤ 8` rows, where discretisation
is so severe (5 or 9 atoms) that removing the tie-breaker collapses the pooled
AUROC by 5–6 points and the comparison itself stops being meaningful.

What the sweep *does* establish is more useful than the prediction it refuted:

* **For `n ≥ 16` the theorem holds tightly in its tie-free form** — gap 0.13,
  0.09, 0.21 at n = 16, 32, 64. Discretisation is essentially not the problem.
* **The tie-breaker is the dominant residual.** At n = 16, where the tie-free
  gap is 0.13, the shipped gap is 0.57 — so ~0.44 of it is the tie-breaker,
  which is a *category-dependent* monotone perturbation and therefore outside
  Lemma 1's reach by construction.
* **`n_k ≡ n` is not the culprit.** We checked directly: at n = 16 all 45
  categories receive exactly 16 calibration images, and the gap is still 0.57.
  (At n = 64 two categories fall short — `mpdd/metal_plate` 50,
  `mvtec_ad/toothbrush` 56 — which is a reason to prefer n ≤ 32 here.)

**What remains untested.** The shipped gap fluctuates 0.16–0.91 with no visible
trend in `n`. We cannot yet say whether that is a systematic tie-breaker effect
or simply noise from the calibration draw, because each `n` was run with a
single draw. Repeating each `n` over several calibration seeds would separate
them, and is not done.

## What this does and does not license

* It **does** justify reporting a pooled cross-dataset AUROC for a conformally
  calibrated detector, under an assumption every few-shot AD paper already makes.
* It **does not** claim that anomalies are ordered by severity across
  categories: `p = 0.02` in one category is not "more anomalous" in any physical
  sense than `p = 0.05` in another. The pooled AUROC measures *decision
  commensurability*, and Theorem 1 is a statement about exactly that.
* It **does** predict the failure we measured: if Assumption A is violated —
  BMAD LiverCT, whose normal slices come from different patients and scanners
  than its calibration slices — Lemma 1 fails, the laws `1 − U_n` stop matching
  across categories, and both the FPR guarantee and the decomposition degrade.
  That dataset is the assumption's empirical boundary, not a counterexample.
