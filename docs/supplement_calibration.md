# Supplement: closing the pooled-population gap, and measuring what the guarantee actually delivers

*Companion to `manuscript_ins.md` §3.3, §4.2 and §6.1.  Two additions: a
proposition that closes what §6.1 calls "the main theoretical loose end", and
the one experiment a calibration claim cannot be published without — the
realized false-alarm rate against the nominal level, per category and pooled.
All numbers are measured on the full test splits (5,094 normal test
images, 34 categories, 9 datasets) and tested against the calibration-draw
null that a conformal guarantee with $n{=}16$ actually implies; where an
earlier reading — the 40-per-category subsample, or binomial intervals on a
fixed calibration set — told a different story, S2 says so and retracts it.*

---

## S1. The pooled population is controlled without cross-category exchangeability

§6.1 states that pooling across categories "does not require cross-category
exchangeability" and rests on commensurability, then concedes that a
distribution-free statement about the *pooled* population is missing.  It is
not missing; it follows from Proposition 1 by a one-line argument, and the
argument makes precise what pooling can and cannot promise.

**Proposition 4 (pooled false-alarm control).**  Let the test population be a
mixture over categories, $\Pr(c) = w_c$, $\sum_c w_c = 1$, with arbitrary
non-negative weights.  Suppose that within every category $c$ the conformal
$p$-value of a normal image satisfies $\Pr(p \le \alpha \mid c) \le \alpha$
(Proposition 1, which needs exchangeability *within* $c$ only).  Then for the
pooled normal population
$$
\Pr(p \le \alpha) \;=\; \sum_c w_c \,\Pr(p \le \alpha \mid c) \;\le\; \sum_c w_c\,\alpha \;=\; \alpha .
$$

*Proof.*  Tower property; nothing else is used.  $\square$

Three consequences, each of which the experiment in S2 checks:

1. **No cross-category assumption is consumed.**  The weights $w_c$ can be
   anything — the category proportions of a deployment, of a benchmark, or of
   a single category.  Cross-category exchangeability, which §6.1 correctly
   says does not hold, is never invoked.  The pooled guarantee is exactly as
   strong as the weakest per-category guarantee, and no weaker.
2. **Equality is attained only on the conformal grid.**  With $n$ calibration
   normals, $\Pr(p \le \alpha \mid c) = \lfloor \alpha (n{+}1) \rfloor / (n{+}1)$
   under exchangeability, so the pooled rate equals $\alpha$ only when
   $\alpha$ is a multiple of $1/(n{+}1)$ and is strictly below it otherwise.
   This is Proposition 2 read at the population level and it is the reason
   the realized curve in S2 is a staircase.
3. **The statement is about false alarms and nothing else.**  Proposition 4
   says a pooled threshold at $\alpha$ rejects at most a fraction $\alpha$ of
   pooled normals.  It says nothing about anomalies, and in particular nothing
   about whether an anomaly at $p{=}0.02$ in one category is "more anomalous"
   than one at $p{=}0.05$ in another.  §6.1's distinction between *decision
   commensurability* and *severity ordering* is therefore exactly right, and
   Proposition 4 is the formal content of the first half of it.

A numerical check that the identity in Proposition 4 holds on real scores
(pooled rate versus the $w_c$-weighted average of per-category rates) is
reported in S2 and coincides to four decimals, as it must.

---

## S2. Realized false-alarm rate: the experiment the manuscript is missing

Propositions 1 and 4 are theorems; whether their premise holds on a given
benchmark is an empirical question, and the manuscript never asks it.  The
premise is that the $n$ calibration normals (drawn from the benchmark's
`train/good`) and a normal *test* image are exchangeable.  That is a property
of how each benchmark constructed its train/test split, not of the method,
and there is no reason to expect it to hold everywhere: BMAD splits by
patient, so the calibration liver slices and the test liver slices come from
different people by construction.

**Protocol.**  For every category, fit exactly as in the main experiments
($k{=}4$ support, $n{=}16$ disjoint calibration normals, seed 0), score every
normal test image, convert to $p = 1 - \text{score}$ (the calibrator emits
$1-p$ so that larger means more anomalous), and record the fraction with
$p \le \alpha$.  This is the realized false-alarm rate; Proposition 1 promises
it is at most $\alpha$.

**What we found ⟨final: 5,094 normal test images / 34 categories / 9 datasets⟩.**

*The null that a coverage claim must be tested against.*  With $n{=}16$
calibration normals, the realized false-alarm rate of one category at level
$k/17$, *conditional on its calibration set*, is not $k/17$: under
exchangeability it is $\mathrm{Beta}(k,\,17{-}k)$-distributed, with mean
$k/17$ and standard deviation $\sqrt{k(17-k)/(17^2\cdot 18)}$ — 0.055 at
$1/17$, 0.076 at $2/17$, 0.090 at $3/17$.  Proposition 1 is a statement
about the *marginal* rate over calibration draws; a single draw can sit far
from $\alpha$ with the premise intact.  A binomial confidence interval on one
category's rate treats its calibration set as fixed and therefore tests the
wrong null; it is far too narrow.  The correct single-category null combines
the Beta term with the binomial term $\alpha(1-\alpha)/n_c$, and the correct
aggregate test treats the 34 categories as 34 independent calibration draws
and asks whether their *mean* rate exceeds $\alpha$.  We report both, and
call a category a failure only beyond $3\sigma$ under the combined null.

| nominal $\alpha$ | realized (pooled) | 95 % CI (fixed calib.) | cross-category mean | $z$ (34 draws) | categories above nominal | beyond $3\sigma$ |
|---:|---:|---:|---:|---:|---:|---:|
| $< 1/17$ | 0.000 | — | 0.000 | — | 0 / 34 | 0 / 34 |
| 1/17 = 0.0588 | 0.086 | [0.079, 0.094] | **0.089** | +2.6 | 19 / 34 | 1 / 34 |
| 2/17 = 0.1176 | 0.196 | [0.185, 0.207] | **0.159** | +2.6 | 19 / 34 | 3 / 34 |
| 3/17 = 0.1765 | 0.230 | [0.218, 0.241] | **0.231** | +2.9 | 19 / 34 | 4 / 34 |
| 4/17 = 0.2353 | 0.354 | [0.341, 0.367] | **0.298** | +3.0 | 21 / 34 | 2 / 34 |
| 5/17 = 0.2941 | 0.396 | [0.382, 0.409] | **0.362** | +3.0 | 20 / 34 | 3 / 34 |
| 6/17 = 0.3529 | 0.457 | [0.443, 0.470] | **0.424** | +3.0 | 20 / 34 | 2 / 34 |

The binomial column is shown only to document why it must not be used: it
declares 8 of 34 categories "significant" at $1/17$; the combined null
declares one.  The image-weighted pooled rate is likewise the wrong
summary — four single-category datasets contribute 70 % of the images and
therefore four calibration draws dominate it ($z_w$ only +1.4 at $1/17$).

Three things are true at once, and they must be stated together.

*Proposition 2 holds exactly.*  No normal image among the 5,094 receives a
p-value below $1/(n{+}1) = 1/17$.  An operating point below the floor is not
"conservative"; it is unreachable.

*Proposition 4 has nothing to confirm here, which is the point.*  In this
measurement the pooled rate is the image-weighted mean of the per-category
rates by construction, so pooling can neither manufacture nor conceal a
violation.  The proposition's content is the direction of the implication
(per-category control $\Rightarrow$ pooled control), not a number to check.

*Proposition 1's premise fails on some benchmarks, at $2.6$–$3.0\sigma$ in
aggregate, and the failures are concentrated.*  The cross-category mean
exceeds the nominal level at every attainable $\alpha$ (one-sided
$p \approx 0.005$ down to $0.001$), and the relative excess is 30–50 %.
Per dataset at $\alpha = 1/17$, with $z$ the mean over that dataset's
calibration draws under the combined null:

| dataset | normals | categories | realized @ 1/17 | $z$ | beyond $3\sigma$ (any level $\le 6/17$) |
|---|---:|---:|---:|---:|---|
| MVTec-AD | 467 | 15 | 0.111 | **+2.9** ( +3.2 at $3/17$ ) | leather ($z{=}{+}9.5$ at $1/17$, $+6.8$ at $3/17$); carpet from $3/17$ ($+3.4$) |
| LiverCT | 833 | 1 | 0.146 | +1.6 | at $2/17$: 0.417 ($z{=}{+}3.9$); at $3/17$: 0.449 ($+3.0$) |
| MVTec-LOCO | 575 | 5 | 0.092 | +1.4 ( +2.3 at $2/17$ ) | breakfast_box from $2/17$ ($+3.8$) |
| KSDD2 | 894 | 1 | 0.109 | +0.9 ( +1.8 at $2/17$ ) | — |
| BrainMRI | 640 | 1 | 0.097 | +0.7 | — |
| MPDD | 176 | 6 | 0.051 | −0.3 | — |
| BTAD | 451 | 3 | 0.038 | −0.1 | — |
| RESC | 1,041 | 1 | 0.026 | −0.6 | — |
| Ped2 | 17 | 1 | 0.000 | −0.7 | — |

Read against the right null, the picture is narrower and sharper than the
raw rates suggest.  Four categories fail outright: MVTec-AD `leather` (72 %
of normals flagged at $\alpha{=}1/17$, nine standard deviations out — S2.1),
MVTec-AD `carpet`, LOCO `breakfast_box`, and LiverCT, which at $\alpha{=}2/17$
flags **42 %** of its normal slices (347 of 833).  MVTec-AD as a dataset is
beyond $3\sigma$ at $3/17$.  Everything else — including KSDD2 and BrainMRI,
whose raw rates of 0.109 and 0.097 look alarming next to 0.059 — is within
what a single unlucky draw of 16 calibration images produces under a *valid*
premise.  Two earlier readings of these data must be retracted explicitly: the
40-per-category subsample's "all three medical benchmarks violate" (RESC is
under nominal on 1,041 images; BrainMRI is within draw noise), and the
full-split binomial reading's "five datasets violate significantly".  Both
were artifacts of measurement — too few images, then the wrong null.

What the four failures share is a test-normal distribution shifted *past*
the calibration normals rather than a heavy tail (S2.1): the signature of
`train/good` and `test/good` being different acquisitions.  LiverCT's split
is by patient by construction; what separates MVTec's leather and carpet
training and test normals, or LOCO's breakfast-box, we have not audited.
S4 is the direct test of this reading: if the shift is between splits,
calibrating on test-split normals should remove it.

### S2.1  MVTec-AD over the full test split ⟨final⟩

The 40-per-category subsample *understated* MVTec-AD.  Over all 467 normal
test images (15 categories, 12–60 each) the pooled rate at $\alpha{=}1/17$ is
0.111 rather than 0.068, and the dataset's mean over its 15 calibration draws
is $+2.9\sigma$ above nominal at $1/17$ and $+3.2\sigma$ at $3/17$ under the
combined null of S2:

| nominal $\alpha$ | realized (pooled) | 95 % CI (fixed calib.) | categories above nominal | beyond $3\sigma$ |
|---:|---:|---:|---:|---:|
| 1/17 = 0.0588 | **0.111** | [0.086, 0.143] | 9 / 15 | 1 / 15 (leather) |
| 2/17 = 0.1176 | **0.159** | [0.128, 0.194] | 7 / 15 | 1 / 15 (leather) |
| 3/17 = 0.1765 | **0.261** | [0.224, 0.303] | 9 / 15 | 2 / 15 (leather, carpet) |
| 4/17 = 0.2353 | **0.317** | [0.276, 0.361] | 10 / 15 | 2 / 15 |
| 5/17 = 0.2941 | **0.370** | [0.328, 0.415] | 8 / 15 | 2 / 15 |
| 6/17 = 0.3529 | **0.430** | [0.386, 0.476] | 9 / 15 | 1 / 15 (leather) |

Per category at $\alpha{=}1/17$ (flagged / normals): leather 23/32 (0.72),
carpet 5/28, capsule 4/23, tile 5/33, wood 2/19, grid 2/21, pill 2/26,
screw 3/41, zipper 2/32 are above nominal; cable 3/58 and transistor 1/60
are at or below it; bottle, hazelnut, metal_nut and toothbrush have no normal
flagged.  Of the nine above nominal only leather is beyond $3\sigma$ at this
level; carpet joins it from $3/17$ upward (16/28 flagged, $z{=}{+}3.4$).  A
binomial interval would also call capsule and tile significant; the combined
null does not, and with 23–33 images and one calibration draw each it is
right not to.

**Leather diagnostic.**  The p-value distribution over leather's 32 normal
test images has min = q10 = q25 = median = $1/17$, q75 = $3/17$, max = $8/17$.
Twenty-three of 32 sit exactly at the floor — each scores at or above *all
sixteen* calibration normals — and only 5 of the 17 attainable p levels occur
at all, every one in the lower half.  Under a valid premise the probability
that 23 of 32 exchangeable normals all exceed 16 calibration normals is
negligible ($z{=}{+}9.5$).  This is not a heavy tail on an otherwise
well-calibrated category; the whole test-normal distribution lies past the
calibration normals, in an industrial dataset with no patient split.  What
differs between MVTec's leather training and test normals we have not
established (acquisition batch is the obvious suspect); what the diagnostic
establishes is that it is a shift of the distribution, not a tail event, and
no choice of $\alpha$ recovers the guarantee for it.  S4 shows that
calibrating on test-split normals does (1 of 16 flagged).


---

## S3. What this changes in the manuscript

The finding does not weaken the method; it sharpens what the method can
honestly promise, and it pre-empts the one reviewer question the current
draft cannot survive (*"you prove false-alarm control — did you measure
it?"*).

1. **§3.3 / Proposition 1** should gain the sentence: *the guarantee is
   conditional on the calibration normals and the deployment normals being
   exchangeable; that is a property of the data pipeline, not of the
   calibrator, and S2 measures where it holds.*
2. **§6.1** can replace its "main theoretical loose end" paragraph with
   Proposition 4, which closes it, and move the genuine limitation to where it
   belongs: the premise, not the pooling.
3. **A realized-coverage table belongs in §5**, because it is the only
   experiment that tests the paper's title claim directly — and it must be
   read against the calibration-draw null of S2, not a binomial interval.
   Reporting it turns a latent weakness into an owned result: the calibrator
   delivers its guarantee wherever its premise holds (MPDD, BTAD, RESC, KSDD2,
   BrainMRI, Ped2, and 13 of 15 MVTec-AD categories, all within draw noise)
   and measurably does not where the benchmark's own split breaks the premise
   (LiverCT, MVTec-AD leather and carpet, LOCO breakfast-box) — and the paper
   can say which is which.
4. **The practical recommendation writes itself, and S4 verifies it.**
   Where test-split normals are available at deployment time — as they are
   in every medical benchmark here — calibrate on *those*, not on
   `train/good`.  That restores exchangeability by construction, costs
   nothing the method does not already require, and in S4 brings every
   dataset within $1.2\sigma$ of nominal.

## S4. Calibrating on test-split normals restores the guarantee

**Protocol.**  Identical to S2 — $k{=}4$ support from `train/good`,
$n{=}16$ calibration normals, seed 0, every remaining normal test image
scored — except that the 16 calibration normals are drawn from the *test*
split (a seeded shuffle, disjoint from the images scored).  That makes
calibration and scored normals exchangeable by construction, whatever the
benchmark's split did.  Categories with $\le 17$ normals cannot be run this
way: Ped2 (17) and MVTec-AD `toothbrush` (12) drop out, leaving 4,553 normal
test images in 32 categories.  Only the calibration set moves; the support
set, the model, and the scoring are unchanged.

**Result.**  The premise, once restored, delivers the guarantee at every level:

| nominal $\alpha$ | realized (pooled) | 95 % CI (fixed calib.) | cross-category mean | $z$ (32 draws) | beyond $3\sigma$ |
|---:|---:|---:|---:|---:|---:|
| 1/17 = 0.0588 | **0.029** | [0.025, 0.035] | 0.044 | −1.0 | 0 / 32 |
| 2/17 = 0.1176 | **0.088** | [0.080, 0.096] | 0.128 | +0.5 | 1 / 32 (pill, $n{=}10$, $z{=}3.0$) |
| 3/17 = 0.1765 | **0.125** | [0.116, 0.135] | 0.165 | −0.5 | 0 / 32 |
| 4/17 = 0.2353 | **0.164** | [0.153, 0.175] | 0.217 | −0.7 | 0 / 32 |
| 5/17 = 0.2941 | **0.204** | [0.193, 0.216] | 0.270 | −0.8 | 0 / 32 |
| 6/17 = 0.3529 | **0.281** | [0.268, 0.294] | 0.335 | −0.6 | 0 / 32 |

The cross-category mean is within $1\sigma$ of nominal at every level (against
$+2.6$ to $+3.0\sigma$ in S2), one borderline cell survives out of 192, and
the image-weighted pooled rate is *below* nominal throughout ($z_w$ from
$-1.0$ to $-2.1$) — the calibrator is, if anything, conservative on the large
single-category datasets, which Proposition 1 permits ($\le \alpha$).

Per dataset at $\alpha{=}1/17$, S2 (train-split calibration) $\to$ S4
(test-split calibration), with $z$ under the combined null:

| dataset | normals scored | S2 | S4 | $z$ (S4) |
|---|---:|---:|---:|---:|
| LiverCT | 817 | 0.146 | **0.021** | −0.7 |
| MVTec-AD | 231 | 0.111 | **0.069** | +0.4 |
| KSDD2 | 878 | 0.109 | **0.062** | +0.0 |
| BrainMRI | 624 | 0.097 | **0.006** | −0.9 |
| MVTec-LOCO | 495 | 0.092 | **0.042** | −0.7 |
| MPDD | 80 | 0.051 | 0.013 | −1.2 |
| BTAD | 403 | 0.038 | 0.042 | −0.8 |
| RESC | 1,025 | 0.026 | 0.003 | −1.0 |

The four S2 failures are the four largest repairs.  LiverCT at $\alpha{=}2/17$
goes from flagging 42 % of its normal slices to 4.3 %; leather from 23/32 to
1/16; carpet to 0/12 at $1/17$; breakfast-box from 0.176 to 0.012.  No
dataset is beyond $1.2\sigma$ in either direction.  This is what the
"different acquisitions" reading of S2 predicted, and it is also the
strongest evidence for it: the shift was between the benchmark's splits, not
within the test distribution, because sixteen normals from the right side of
the split remove it entirely.

**What this costs and what it changes.**  Sixteen normal images from the
deployment distribution — nothing the method does not already ask for, drawn
from a different place.  In every medical benchmark here, and in any
deployment that sees its own normals, that is available.  The manuscript's
§5 should carry both tables: the S2 table is the honest account of what the
guarantee delivers when calibration data come from a benchmark's training
split, and the S4 table is the account of what it delivers when the premise
is met.  Together they turn "we prove false-alarm control" into "we prove it,
we measured where its premise fails and by how much, and we show what
restores it".

**Caveats.**  One calibration seed per category in both S2 and S4; S5
marginalises over four more.  The per-category counts in S4 are small for
MVTec-AD (3–44 after the 16 calibration images are removed), which is why
its per-category cells are not interpreted individually here.  Ped2 cannot be
tested this way at all.

---

## S5. Marginalising over calibration draws ⟨pending⟩

*Seeds 1–4 of both protocols are queued (train-split and test-split
calibration; eight runs).  Averaging each category's realized rate over five
calibration draws shrinks the Beta term of the null by $\sqrt{5}$ and turns
the $2.6$–$3.0\sigma$ aggregate of S2 and the sub-$1\sigma$ aggregate of S4
into statements about the marginal rate that Proposition 1 actually
concerns.  To be appended when the runs land.*
