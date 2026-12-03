#!/usr/bin/env python3
"""Cross-DATASET unified AUROC: one score population over all ten benchmarks.

The per-dataset "unified" column pools categories *within* a dataset, and it is
blank for the six single-category benchmarks because there is nothing to pool.
This script does the harder thing: it throws every test image of every dataset
into **one** population and asks for a single AUROC.

That is the strongest test of component ③. A detector whose scores are only
meaningful relative to its own category will collapse here; one that emits a
calibrated quantity should not. To make the comparison decide something rather
than assert it, we compute the same number two ways for every method:

  * ``calibrated``  - the score the method actually outputs (for CANVAS, the
                      conformal p-value; for everything else, its own score);
  * ``raw``         - the pre-calibration score, where the method exposes one.

If conformal calibration is doing the work we claim, CANVAS's calibrated column
should be far above its raw column, and above the baselines. If the gap is
small, the claim is weaker than we said.
"""
from __future__ import annotations

import argparse, glob, json, os, sys
from typing import Any, Dict, List

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
import numpy as np

from canvasad.metrics import average_precision, f1_max, roc_auc

def _home(*parts):
    """Workspace root for results, checkpoints and data: $CANVASAD_HOME, default ./work."""
    import os as _os
    return _os.path.join(_os.environ.get("CANVASAD_HOME", "work"), *parts)



DATASETS = ["mvtec_ad", "visa", "mvtec_loco", "mpdd", "btad", "ksdd2", "ped2",
            "brainmri", "liverct", "resc"]


def load_samples(results: str, method: str, datasets: List[str]):
    out = []
    for d in datasets:
        p = os.path.join(results, method, d + ".json")
        if not os.path.exists(p):
            return None, d
        r = json.load(open(p, encoding="utf-8"))
        s = r.get("samples")
        if not s:
            return None, d + " (no per-sample scores; re-run to record them)"
        for x in s:
            out.append({**x, "dataset": d})
    return out, None


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default=_home("results"))
    ap.add_argument("--datasets", default=",".join(DATASETS))
    ap.add_argument("--methods", default=None)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    ds = [d for d in a.datasets.split(",") if d]
    methods = (a.methods.split(",") if a.methods
               else sorted(os.path.basename(p) for p in glob.glob(os.path.join(a.results, "*"))
                           if os.path.isdir(p)))

    print("Cross-dataset unified protocol: every test image of {} datasets in ONE\n"
          "score population, one AUROC. `raw` is the same computation on the\n"
          "pre-calibration score where a method exposes one.\n".format(len(ds)))
    print("%-14s %8s %8s %8s   %8s %8s" % ("method", "n", "AUROC", "AP", "raw AUROC", "delta"))
    rows = []
    for m in methods:
        smp, miss = load_samples(a.results, m, ds)
        if smp is None:
            print("%-14s  skipped (missing %s)" % (m, miss))
            continue
        y = np.array([x["label"] for x in smp])
        sc = np.array([x["score"] for x in smp], dtype=np.float64)
        raw = np.array([x.get("score_raw", x["score"]) for x in smp], dtype=np.float64)
        auc = roc_auc(y, sc) * 100
        ap_ = average_precision(y, sc) * 100
        auc_raw = roc_auc(y, raw) * 100
        rows.append({"method": m, "n": int(len(y)), "auroc": auc, "ap": ap_,
                     "f1max": f1_max(y, sc) * 100, "auroc_raw": auc_raw,
                     "delta": auc - auc_raw})
        print("%-14s %8d %8.2f %8.2f   %8.2f %+8.2f" % (m, len(y), auc, ap_, auc_raw, auc - auc_raw))
    rows.sort(key=lambda r: -r["auroc"])
    print("\nranked by cross-dataset AUROC:")
    for i, r in enumerate(rows, 1):
        print("  %2d. %-14s %6.2f" % (i, r["method"], r["auroc"]))
    if a.out:
        os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
        json.dump(rows, open(a.out, "w"), indent=2)
        print("\n->", a.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
