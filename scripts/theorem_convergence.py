#!/usr/bin/env python3
"""Does the Theorem-1 gap really vanish like 1/n?

`docs/theory.md` proves AUROC_pooled = sum_j q_j AUROC_j for continuous scores,
and attributes the measured 0.62-point residual to two finite-sample effects:

  (i)  **discretisation** - the conformal p-value has only n+1 atoms, so
       inter-category ties are common and the half-credit convention perturbs
       the identity at order 1/n;
  (ii) **the tie-breaker** - we add a strictly monotone 1e-6 perturbation to
       restore ranking inside an atom, and that function is category-dependent,
       which Lemma 1 does not govern.

The two are separable without re-running anything: the tie-break is 1e-6 while
the atom spacing is 1/(n+1) >= 1/129, so rounding the score back onto the atom
grid recovers the exact p-value. We therefore report the gap **with** and
**without** the tie-breaker at each n. Prediction: the tie-free gap falls like
1/n; whatever remains in the tie-broken column is effect (ii).
"""
from __future__ import annotations
import argparse, glob, json, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
import numpy as np

from canvasad.metrics import roc_auc

def _home(*parts):
    """Workspace root for results, checkpoints and data: $CANVASAD_HOME, default ./work."""
    import os as _os
    return _os.path.join(_os.environ.get("CANVASAD_HOME", "work"), *parts)




def gap_for(root: str, n: int, datasets):
    """Returns (pooled, predicted, pooled_tiefree, predicted_tiefree)."""
    cats = {}
    for d in datasets:
        p = os.path.join(root, "canvas_l", "%s_ncal%d.json" % (d, n))
        if not os.path.exists(p):
            return None
        for s in json.load(open(p, encoding="utf-8")).get("samples") or []:
            key = (d, s["category"])
            cats.setdefault(key, ([], []))
            cats[key][0].append(s["label"])
            cats[key][1].append(s["score"])
    if not cats:
        return None
    step = 1.0 / (n + 1)

    def tiefree(v):
        # score = 1 - p + eps, eps < 1e-6 << step: round back onto the atom grid
        return 1.0 - np.round((1.0 - np.asarray(v)) / step) * step

    ys, ss, ts = [], [], []
    num = den = num_t = den_t = 0.0
    for (y, s) in cats.values():
        y = np.asarray(y); s = np.asarray(s, dtype=float); t = tiefree(s)
        ys.append(y); ss.append(s); ts.append(t)
        n_a = int((y == 1).sum())
        if n_a == 0 or (y == 0).sum() == 0:
            continue
        a, a_t = roc_auc(y, s), roc_auc(y, t)
        if a == a:
            num += n_a * a * 100; den += n_a
        if a_t == a_t:
            num_t += n_a * a_t * 100; den_t += n_a
    y = np.concatenate(ys)
    return (roc_auc(y, np.concatenate(ss)) * 100, num / max(den, 1),
            roc_auc(y, np.concatenate(ts)) * 100, num_t / max(den_t, 1))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=_home("results_ncal_sweep"))
    ap.add_argument("--ns", default="4,8,16,32,64")
    ap.add_argument("--datasets",
                    default="mvtec_ad,visa,mvtec_loco,mpdd,btad,ksdd2,brainmri,liverct,resc")
    a = ap.parse_args()
    ds = a.datasets.split(",")
    print("Theorem 1 gap vs calibration size. UCSD Ped2 is excluded: it ships 16\n"
          "training clips in total, so it cannot supply n > 12.\n")
    print("%4s %9s %10s %8s | %9s %10s %8s %9s"
          % ("n", "pooled", "predicted", "gap", "pooled_tf", "pred_tf", "gap_tf", "gap_tf*n"))
    rows = []
    for n in [int(x) for x in a.ns.split(",")]:
        r = gap_for(a.root, n, ds)
        if r is None:
            print("%4d   (missing)" % n)
            continue
        pooled, pred, pooled_t, pred_t = r
        g, g_t = abs(pooled - pred), abs(pooled_t - pred_t)
        print("%4d %9.2f %10.2f %8.2f | %9.2f %10.2f %8.2f %9.1f"
              % (n, pooled, pred, g, pooled_t, pred_t, g_t, g_t * n))
        rows.append({"n": n, "pooled": pooled, "predicted": pred, "gap": g,
                     "pooled_tiefree": pooled_t, "predicted_tiefree": pred_t,
                     "gap_tiefree": g_t})
    if len(rows) >= 3:
        n = np.array([r["n"] for r in rows], float)
        g = np.array([r["gap_tiefree"] for r in rows], float)
        ok = g > 0
        if ok.sum() >= 3:
            slope = np.polyfit(np.log(n[ok]), np.log(g[ok]), 1)[0]
            print("\nlog-log slope of the tie-free gap vs n: %.2f" % slope)
            print("(-1 would be exactly 1/n; the last column should be roughly "
                  "constant if so)")
    json.dump(rows, open(os.path.join(a.root, "convergence.json"), "w"), indent=2)
    return 0


if __name__ == "__main__":
    sys.exit(main())
