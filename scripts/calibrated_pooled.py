#!/usr/bin/env python3
"""Pooled AUROC with every method calibrated the same way.

Reads runs made with ``run_bench.py --conformal-wrap`` (each sample carries the
calibrated ``score`` and the uncalibrated ``score_raw``) and reports, per method,
over all test images of the chosen datasets in ONE ranking:

  pooled (calibrated) | pooled (raw) | Theorem-1 prediction | residual

The prediction is the anomaly-weighted mean of the per-category AUROCs.  It is
the same for both columns, because a monotone per-category transform cannot move
a per-category AUROC (Prop. 3); the script asserts that.
"""
from __future__ import annotations

import argparse, json, os, sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
import numpy as np

from canvasad.metrics import average_precision, f1_max, roc_auc

NINE = ["mvtec_ad", "visa", "mvtec_loco", "mpdd", "btad", "ksdd2", "ped2", "brainmri", "resc"]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", required=True)
    ap.add_argument("--methods", default="patchcore,univad,winclip+")
    ap.add_argument("--datasets", default=",".join(NINE))
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    ds = [d for d in a.datasets.split(",") if d]
    rows = []
    print("%-10s %7s %5s  %9s %9s %9s %8s   %7s %7s" % (
        "method", "n", "cats", "pooled", "raw", "predicted", "residual", "AP", "F1max"))
    for m in [x for x in a.methods.split(",") if x]:
        y, sc, raw, cat, miss = [], [], [], [], None
        for d in ds:
            p = os.path.join(a.results, m, d + ".json")
            if not os.path.exists(p):
                miss = d
                break
            for x in json.load(open(p, encoding="utf-8"))["samples"]:
                y.append(x["label"]); sc.append(x["score"]); raw.append(x["score_raw"])
                cat.append(d + "/" + x["category"])
        if miss:
            print("%-10s skipped (missing %s)" % (m, miss))
            continue
        y, sc, raw, cat = np.array(y), np.array(sc, float), np.array(raw, float), np.array(cat)
        num = den = 0.0
        worst = 0.0
        for c in sorted(set(cat)):
            k = cat == c
            if y[k].min() == y[k].max():
                continue                                  # no anomaly or no normal here
            a_cal, a_raw = roc_auc(y[k], sc[k]), roc_auc(y[k], raw[k])
            worst = max(worst, abs(a_cal - a_raw))
            num += a_cal * y[k].sum(); den += y[k].sum()
        pred = 100 * num / den
        r = {"method": m, "n": int(len(y)), "categories": int(len(set(cat))),
             "pooled_calibrated": 100 * roc_auc(y, sc), "pooled_raw": 100 * roc_auc(y, raw),
             "predicted": pred, "ap": 100 * average_precision(y, sc), "f1max": 100 * f1_max(y, sc),
             "max_per_category_auroc_change": 100 * worst}
        r["residual"] = abs(r["pooled_calibrated"] - pred)
        rows.append(r)
        print("%-10s %7d %5d  %9.2f %9.2f %9.2f %8.2f   %7.2f %7.2f" % (
            m, r["n"], r["categories"], r["pooled_calibrated"], r["pooled_raw"], pred,
            r["residual"], r["ap"], r["f1max"]))
        assert worst < 1e-9, "calibration changed a per-category AUROC by %g" % worst
    if a.out:
        os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
        json.dump(rows, open(a.out, "w"), indent=2)
        print("->", a.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
