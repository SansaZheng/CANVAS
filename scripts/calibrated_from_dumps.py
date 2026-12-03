#!/usr/bin/env python3
"""Pooled AUROC with EVERY method given CANVAS's per-category conformal calibration.

Input: the score dumps written by scripts/dump_scores.py (one GPU pass per method:
raw scores of the held-out train normals, in the seed-0 permutation order, and of
every test image).  The first 16 pool scores of a category are therefore the very
calibration images CANVAS-L uses, so calibrating a baseline here is the same
procedure on the same held-out normals.  Everything below runs on CPU in seconds.

Reported per method over the nine paper benchmarks in ONE ranking: calibrated and
raw pooled AUROC, the Theorem-1 prediction (anomaly-weighted mean of per-category
AUROCs), and the spread over 200 re-draws of the 16 calibration normals.

    python scripts/calibrated_from_dumps.py --root """
import argparse, json, sys, glob, os
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
import numpy as np
from canvasad.metrics import roc_auc, average_precision, f1_max
from canvasad.models.rsc import ConformalCalibrator
_ap = argparse.ArgumentParser()
_ap.add_argument("--root", default=os.environ.get("CANVASAD_HOME", "work"),
                 help="folder holding scores_<method>.json (and scores_<method>_visa.json)")
_ap.add_argument("--out", default=None)
_a = _ap.parse_args()
R = _a.root
NINE = ["mvtec_ad","visa","mvtec_loco","mpdd","btad","ksdd2","ped2","brainmri","resc"]
names = sorted(set(os.path.basename(f)[7:-5].replace("_visa","") for f in glob.glob(R+"/scores_*.json")))
print("dumps:", names)
out = []
for m in names:
    data = {}
    meta = None
    for f in (R+"/scores_%s.json"%m, R+"/scores_%s_visa.json"%m):
        if os.path.exists(f):
            d = json.load(open(f)); meta = {k: d[k] for k in d if k.startswith("_")}; data.update(d["data"])
    if any(k not in data for k in NINE):
        print("%-11s missing %s" % (m, [k for k in NINE if k not in data])); continue
    def run(draw=None, n=16):
        y, cal, raw, cat, ncal = [], [], [], [], []
        for k in NINE:
            for c, v in data[k].items():
                pool = np.asarray(v["pool"], float)
                sel = pool[:n] if draw is None else draw.permutation(pool)[:n]
                t = np.asarray(v["test"], float)
                cc = ConformalCalibrator().fit(sel)
                y += list(t[:,1].astype(int)); raw += list(t[:,0]); cal += list(cc.score(t[:,0]))
                cat += [k+"/"+c]*len(t); ncal.append(len(sel))
        y, cal, raw, cat = np.array(y), np.array(cal), np.array(raw), np.array(cat)
        num = den = 0.0
        for c in set(cat):
            kk = cat == c
            if y[kk].min() == y[kk].max(): continue
            num += roc_auc(y[kk], raw[kk]) * y[kk].sum(); den += y[kk].sum()
        return dict(n=len(y), cats=len(set(cat)), anom=int(y.sum()), pooled_cal=100*roc_auc(y,cal), pooled_raw=100*roc_auc(y,raw),
                    predicted=100*num/den, ap=100*average_precision(y,cal), f1=100*f1_max(y,cal), ncal_min=min(ncal))
    r = run()
    draws = [run(np.random.default_rng(s))["pooled_cal"] for s in range(200)]
    r.update(method=m, k_shot=meta["_k_shot"], draws_mean=float(np.mean(draws)), draws_std=float(np.std(draws)),
             draws_min=float(np.min(draws)), draws_max=float(np.max(draws)))
    out.append(r)
    print("%-11s k=%s n=%d cats=%d anom=%d | calibrated %.2f  raw %.2f  predicted %.2f  residual %.2f | AP %.2f F1max %.2f | 200 draws: %.2f +- %.2f [%.2f, %.2f] | min n_cal %d"
          % (m, r["k_shot"], r["n"], r["cats"], r["anom"], r["pooled_cal"], r["pooled_raw"], r["predicted"], abs(r["pooled_cal"]-r["predicted"]),
             r["ap"], r["f1"], r["draws_mean"], r["draws_std"], r["draws_min"], r["draws_max"], r["ncal_min"]))
if _a.out:
    json.dump(out, open(_a.out, "w"), indent=1)
    print("->", _a.out)
