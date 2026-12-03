#!/usr/bin/env python3
"""Seed variance and paired significance tests.

A 4-shot number from a single support set is a sample, not a measurement: which
four normal images you happen to draw moves individual MVTec-AD categories by
several AUROC points. This reads the per-seed result files written by
``scripts/seed_sweep.sh`` and reports, per dataset:

  * **mean +- std of the dataset-level metric across seeds** - the number a paper
    should print instead of a single run;
  * a **paired test against a reference method**, computed over
    ``(category, seed)`` pairs rather than over seeds alone.

Why pair on (category, seed): with 5 seeds a sign-permutation test over seeds
cannot produce a p-value below 2/2^5 = 0.0625, so *no* result could ever be
called significant, however large. Every method sees the identical support set
for a given (category, seed), so those are genuinely matched observations, and
15 categories x 5 seeds gives 75 of them on MVTec-AD. We report the paired
t-test and the Wilcoxon signed-rank test on those pairs; when they disagree,
believe Wilcoxon, since per-category AUROC differences are not normal.
"""
from __future__ import annotations

import argparse, json, os, sys
from typing import Dict, List, Optional, Tuple

import numpy as np

def _home(*parts):
    """Workspace root for results, checkpoints and data: $CANVASAD_HOME, default ./work."""
    import os as _os
    return _os.path.join(_os.environ.get("CANVASAD_HOME", "work"), *parts)




def load_seed(root: str, method: str, dataset: str, seed: int):
    p = os.path.join(root, method, "{}_seed{}.json".format(dataset, seed))
    if not os.path.exists(p):
        return None
    return json.load(open(p, encoding="utf-8"))


def dataset_level(root, method, dataset, seeds, metric) -> Optional[np.ndarray]:
    vals = []
    for s in seeds:
        r = load_seed(root, method, dataset, s)
        if r is None:
            return None
        v = r["mean"].get(metric)
        if v is None or v != v:
            return None
        vals.append(float(v))
    return np.array(vals)


def paired_cells(root, a_m, b_m, dataset, seeds, metric) -> Tuple[np.ndarray, np.ndarray]:
    """Matched (category, seed) values for two methods."""
    xa, xb = [], []
    for s in seeds:
        ra, rb = load_seed(root, a_m, dataset, s), load_seed(root, b_m, dataset, s)
        if ra is None or rb is None:
            continue
        pa, pb = ra.get("per_category", {}), rb.get("per_category", {})
        for c in sorted(set(pa) & set(pb)):
            va, vb = pa[c].get(metric), pb[c].get(metric)
            if va is None or vb is None or va != va or vb != vb:
                continue
            xa.append(float(va))
            xb.append(float(vb))
    return np.array(xa), np.array(xb)


def tests(a: np.ndarray, b: np.ndarray) -> Dict[str, float]:
    out = {"n_pairs": int(len(a)), "mean_delta": float((a - b).mean())}
    try:
        from scipy import stats
        out["t_p"] = float(stats.ttest_rel(a, b).pvalue)
        try:
            out["wilcoxon_p"] = float(stats.wilcoxon(a, b).pvalue)
        except ValueError:                      # all differences zero
            out["wilcoxon_p"] = 1.0
    except Exception:
        d = a - b
        se = d.std(ddof=1) / max(np.sqrt(len(d)), 1e-9)
        out["t_p"] = float("nan") if se == 0 else float(
            2 * (1 - 0.5 * (1 + np.math.erf(abs(d.mean() / se) / np.sqrt(2)))))
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default=_home("results_seeds"))
    ap.add_argument("--datasets", default="mvtec_ad,visa,mvtec_loco")
    ap.add_argument("--methods", default="canvas_l,univad,winclip+,patchcore")
    ap.add_argument("--reference", default="canvas_l")
    ap.add_argument("--seeds", default="0,1,2,3,4")
    ap.add_argument("--metric", default="I-AUROC")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    seeds = [int(x) for x in a.seeds.split(",")]
    rows = []

    print("%s, %d seeds. Dataset-level mean +- std across seeds, then a paired\n"
          "test against %s over matched (category, seed) cells.\n"
          % (a.metric, len(seeds), a.reference))
    for d in a.datasets.split(","):
        print("=== %s ===" % d)
        for m in a.methods.split(","):
            v = dataset_level(a.results, m, d, seeds, a.metric)
            if v is None:
                print("  %-12s (incomplete)" % m)
                continue
            line = "  %-12s %6.2f +- %4.2f  [%s]" % (
                m, v.mean(), v.std(ddof=1),
                " ".join("%.1f" % x for x in v))
            rec = {"dataset": d, "method": m, "metric": a.metric,
                   "mean": float(v.mean()), "std": float(v.std(ddof=1)),
                   "per_seed": v.tolist()}
            if m != a.reference:
                xa, xb = paired_cells(a.results, a.reference, m, d, seeds, a.metric)
                if len(xa) >= 3:
                    t = tests(xa, xb)
                    star = "*" if min(t.get("wilcoxon_p", 1), t.get("t_p", 1)) < 0.05 else " "
                    line += "   delta %+6.2f  n=%d  t p=%.2e  wilcoxon p=%.2e %s" % (
                        t["mean_delta"], t["n_pairs"], t["t_p"],
                        t.get("wilcoxon_p", float("nan")), star)
                    rec.update(t)
            print(line)
            rows.append(rec)
    print("\n* = p < 0.05 by the more conservative of the two tests.")
    if a.out:
        os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
        json.dump(rows, open(a.out, "w"), indent=2)
        print("->", a.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
