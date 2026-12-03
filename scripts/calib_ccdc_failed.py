# -*- coding: utf-8 -*-
"""Contamination-Corrected Deployment Calibration (CCDC).

Diagnosis (measured): calibrating on train/good is anti-conservative, because
the calibration normals share an acquisition session with the support set that
built the memory bank, while the deployment normals do not.

The obvious repair - calibrate on deployment normals - needs labels.  What a
deployment actually has is an UNLABELLED pool: normals plus an unknown fraction
pi of anomalies.  Calibrating on that pool raw is safe but weak (ICML'25): the
anomalies inflate the upper quantiles, so the threshold is too high and power
is lost.  CCDC removes exactly that inflation.

If anomalies are stochastically larger, the deployment mixture is
    F(t) = (1-pi) F_normal(t) + pi F_anom(t),
and below the anomaly support F(t) = (1-pi) F_normal(t).  So the normal
(1-alpha) quantile is the mixture quantile at level (1-alpha)(1-pi):

    tau = Quantile( T_deploy , (1-alpha) * (1-pi) )

That is the whole method.  It needs no labels, no features, and no retraining -
only the deployment scores and pi.

pi is either known (a line's scrap rate is a production statistic) or estimated.
Note the estimator must NOT be Storey on train-calibrated p-values: those
p-values carry the very bias we are removing, which pushes pi the wrong way and
makes the correction worse.  We use a mixture-free estimate from the score
histogram instead, and report sensitivity to pi being wrong.

PROTOCOL.  The deployment pool is split in half: DEPLOY (treated as unlabelled,
used to calibrate) and EVAL (used only to measure).  Labels are read on EVAL
alone, and only by the evaluator, never by a method.
"""
import glob, json, os, sys
import numpy as np

def _home(*parts):
    """Workspace root for results, checkpoints and data: $CANVASAD_HOME, default ./work."""
    import os as _os
    return _os.path.join(_os.environ.get("CANVASAD_HOME", "work"), *parts)



ALPHA = 0.05
REPS = 200
SEED = 0


def q(x, u):
    """CONFORMAL quantile, not the naive empirical one.

    np.quantile(x, 1-alpha) sits at roughly the (1-alpha)n-th order statistic,
    whose exceedance probability for a fresh draw is about (1-alpha)(n+1)/n -
    anti-conservative, and badly so at small n (at n=20, alpha=0.05 it leaks
    9.5% rather than 5%).  The split-conformal threshold is the
    ceil((n+1)(1-alpha))-th smallest value, which is exactly what makes the
    finite-sample guarantee hold.  Using the naive version inflated EVERY
    method below, including the oracle, and would have been read as evidence
    of the very effect this study is measuring."""
    x = np.sort(np.asarray(x, float))
    n = x.size
    if n == 0:
        return float("inf")
    k = int(np.ceil((n + 1) * min(max(u, 0.0), 1.0)))
    if k > n:
        return float("inf")
    return float(x[k - 1])


def pi_valley(t):
    """Mixture-free contamination estimate: the deepest gap in the score
    histogram, i.e. the fraction of the pool above the widest low-density
    valley.  Crude on purpose - it uses no calibration set, so it cannot
    inherit the train-split bias."""
    s = np.sort(t)
    if s.size < 20:
        return 0.5
    lo, hi = np.quantile(s, 0.10), np.quantile(s, 0.90)
    grid = np.linspace(lo, hi, 64)
    dens = np.array([np.mean(np.abs(s - g) < (hi - lo) / 16 + 1e-12) for g in grid])
    cut = grid[int(np.argmin(dens))]
    return float(np.clip(np.mean(s > cut), 0.02, 0.95))


def run_category(pool, test, rng):
    """returns dict method -> (realized FPR on EVAL normals, TPR on EVAL anomalies)"""
    s, y = test[:, 0], test[:, 1].astype(int)
    idx = rng.permutation(len(s))
    half = len(s) // 2
    dep, ev = idx[:half], idx[half:]
    s_dep, s_ev, y_ev = s[dep], s[ev], y[ev]
    norm_ev, anom_ev = s_ev[y_ev == 0], s_ev[y_ev == 1]
    if norm_ev.size < 5 or anom_ev.size < 5:
        return None
    pi_true = float(np.mean(test[:, 1]))

    cal_train = rng.choice(pool, min(100, pool.size), replace=False)
    dep_norm = s_dep[test[dep, 1].astype(int) == 0]        # ORACLE ONLY
    out = {}

    def score(tau):
        return (float(np.mean(norm_ev > tau)), float(np.mean(anom_ev > tau)))

    # (a) standard: calibrate on train/good - the failure we measured
    out["train"] = score(q(cal_train, 1 - ALPHA))
    # (b) raw unlabelled deployment pool - safe but weak (ICML'25 regime)
    out["pool_raw"] = score(q(s_dep, 1 - ALPHA))
    # (c) ours, pi known
    out["ccdc_pi_true"] = score(q(s_dep, (1 - ALPHA) * (1 - pi_true)))
    # (c') ours, pi estimated from the score histogram
    out["ccdc_pi_hat"] = score(q(s_dep, (1 - ALPHA) * (1 - pi_valley(s_dep))))
    # (c'') sensitivity: pi wrong by +/- 20% relative
    for tag, f in (("ccdc_pi_lo", 0.8), ("ccdc_pi_hi", 1.2)):
        out[tag] = score(q(s_dep, (1 - ALPHA) * (1 - min(0.95, pi_true * f))))
    # (d) oracle: labelled deployment normals - the upper bound
    if dep_norm.size >= 20:
        out["oracle"] = score(q(dep_norm, 1 - ALPHA))
    return out


METHODS = ["train", "pool_raw", "ccdc_pi_hat", "ccdc_pi_true",
           "ccdc_pi_lo", "ccdc_pi_hi", "oracle"]
LABEL = {"train": "(a) train/good  [standard]",
         "pool_raw": "(b) unlabelled pool, raw",
         "ccdc_pi_hat": "(c) CCDC, pi estimated  <-- ours",
         "ccdc_pi_true": "(c) CCDC, pi known      <-- ours",
         "ccdc_pi_lo": "     CCDC, pi 20% too low",
         "ccdc_pi_hi": "     CCDC, pi 20% too high",
         "oracle": "(d) labelled normals [oracle]"}

files = sorted(glob.glob(_home("scores_*.json")))
files = [f for f in files if "_visa" not in f]
print(f"target false-alarm rate alpha = {ALPHA}   splits per category = {REPS}\n")
for f in files:
    o = json.load(open(f))
    if o.get("_failed"):
        continue
    det = o["_scorer"]
    rng = np.random.default_rng(SEED)
    agg = {m: [] for m in METHODS}
    ncat = 0
    for ds, cats in o["data"].items():
        for cat, d in cats.items():
            pool = np.asarray(d["pool"], float)
            test = np.asarray(d["test"], float)
            if pool.size < 30 or test.size < 30:
                continue
            acc = {m: [] for m in METHODS}
            ok = 0
            for _ in range(REPS):
                r = run_category(pool, test, rng)
                if r is None:
                    continue
                ok += 1
                for m in METHODS:
                    if m in r:
                        acc[m].append(r[m])
            if ok == 0:
                continue
            ncat += 1
            for m in METHODS:
                if acc[m]:
                    agg[m].append(np.mean(acc[m], axis=0))
    print(f"=== {det}   ({ncat} categories) ===")
    print(f"    {'method':34s} {'FPR':>7s} {'infl':>7s} {'TPR':>7s}")
    for m in METHODS:
        if not agg[m]:
            continue
        fpr, tpr = np.mean(agg[m], axis=0)
        print(f"    {LABEL[m]:34s} {fpr:7.4f} {fpr/ALPHA:6.2f}x {tpr:7.4f}")
    print()
