"""Numerically verify the pooled-AUROC decomposition on the real results.

THEOREM (informal). Let categories k = 1..K each be conformally calibrated on
their own normals. Then for a normal from category k, the p-value is uniform on
{1/(n_k+1),...,1} -- the SAME law for every k. Hence for any anomaly from
category j and any normal from category k,

    P(s_A^(j) > s_N^(k)) = P(s_A^(j) > U) = P(s_A^(j) > s_N^(j)) = AUROC_j ,

i.e. the OFF-diagonal terms equal the diagonal ones, with no cross-category
assumption. Summing the pooled AUROC over category pairs then gives

    AUROC_pooled  =  sum_j q_j * AUROC_j        (q_j = share of pooled anomalies)

So after calibration the pooled AUROC is just the anomaly-weighted mean of the
per-category AUROCs. Without calibration the off-diagonal terms depend on the
relative score scales and the identity fails in either direction.

This script checks the identity against the measured numbers.
"""
import json, os
import numpy as np
import sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from canvasad.metrics import roc_auc

def _home(*parts):
    """Workspace root for results, checkpoints and data: $CANVASAD_HOME, default ./work."""
    import os as _os
    return _os.path.join(_os.environ.get("CANVASAD_HOME", "work"), *parts)



ROOT = _home("results_cross")
ORDER = ["mvtec_ad", "visa", "mvtec_loco", "mpdd", "btad", "ksdd2", "ped2",
         "brainmri", "liverct", "resc"]


def per_category(method):
    """Returns {(dataset,cat): (labels, calibrated, raw)}."""
    out = {}
    for d in ORDER:
        p = os.path.join(ROOT, method, d + ".json")
        if not os.path.exists(p):
            continue
        for s in json.load(open(p)).get("samples") or []:
            key = (d, s["category"])
            out.setdefault(key, ([], [], []))
            out[key][0].append(s["label"])
            out[key][1].append(s["score"])
            out[key][2].append(s.get("score_raw", s["score"]))
    return {k: (np.array(a), np.array(b, float), np.array(c, float))
            for k, (a, b, c) in out.items()}


for method in ("canvas_l", "univad", "patchcore", "winclip+"):
    cats = per_category(method)
    if not cats:
        continue
    # pooled
    y = np.concatenate([v[0] for v in cats.values()])
    sc = np.concatenate([v[1] for v in cats.values()])
    raw = np.concatenate([v[2] for v in cats.values()])
    pooled_cal = roc_auc(y, sc) * 100
    pooled_raw = roc_auc(y, raw) * 100

    # anomaly-weighted mean of per-category AUROCs (the theorem's prediction)
    num_c = den_c = num_r = den_r = 0.0
    for k, (yy, ss, rr) in cats.items():
        n_a = int((yy == 1).sum())
        if n_a == 0 or (yy == 0).sum() == 0:
            continue
        a_c, a_r = roc_auc(yy, ss), roc_auc(yy, rr)
        if a_c == a_c:
            num_c += n_a * a_c * 100; den_c += n_a
        if a_r == a_r:
            num_r += n_a * a_r * 100; den_r += n_a
    pred_c = num_c / max(den_c, 1)
    pred_r = num_r / max(den_r, 1)
    print("%-11s calibrated: pooled %6.2f  vs predicted %6.2f  |gap| %5.2f"
          % (method, pooled_cal, pred_c, abs(pooled_cal - pred_c)))
    print("%-11s raw       : pooled %6.2f  vs predicted %6.2f  |gap| %5.2f"
          % ("", pooled_raw, pred_r, abs(pooled_raw - pred_r)))
