#!/usr/bin/env python3
"""Sensitivity of the three hyper-parameters a reviewer will ask about.

  * **memory depth** - which ViT blocks feed NPA's bank;
  * **agreement weight** w3 - how hard the semantic stream gates the residual;
  * **conformal level alpha** - the operating point, reported as the realised
    false-alarm rate and the F1 at that threshold, because alpha is a *decision*
    parameter and AUROC is blind to it.

Each is swept one at a time with everything else frozen at the shipped setting.
"""
from __future__ import annotations

import argparse, json, os, sys
from typing import Any, Dict, List

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
import numpy as np
import torch

from canvasad.data.builder import build_dataset, card_for, support_and_calib
from canvasad.metrics import roc_auc
from canvasad.models.backbone import CLIPBackbone
from canvasad.models.canvas import CANVAS

def _home(*parts):
    """Workspace root for results, checkpoints and data: $CANVASAD_HOME, default ./work."""
    import os as _os
    return _os.path.join(_os.environ.get("CANVASAD_HOME", "work"), *parts)



DEPTHS = [(-1,), (-2, -1), (-3, -2, -1), (-4, -3, -2, -1)]
AGREE = [0.0, 0.25, 0.5, 1.0, 2.0]
ALPHAS = [0.01, 0.05, 0.10, 0.20]


def evaluate(m, ds, key, cats, max_per_cat, post_fit=None):
    """Returns (labels, scores, p_values) pooled over the chosen categories.

    `post_fit(state)` runs AFTER fit_category so a sweep can override something
    the fit just built. Setting it before the loop does not work: fit_category
    constructs a fresh RSCFusion per category and silently discards the edit -
    which is exactly why the first w3 sweep came out perfectly flat.
    """
    y, sc, pv = [], [], []
    for cat in cats:
        idx = [i for i in range(len(ds)) if ds.items[i]["category"] == cat]
        if max_per_cat and len(idx) > max_per_cat:
            lab = np.array([ds.items[i]["label"] for i in idx])
            rng = np.random.default_rng(0)
            keep = []
            for v in (0, 1):
                pos = np.flatnonzero(lab == v)
                if pos.size:
                    keep += [idx[j] for j in rng.permutation(pos)[
                        :max(max_per_cat * pos.size // len(idx), 1)]]
            idx = sorted(keep)
        sup, cal = support_and_calib(ds, cat, k_shot=4, n_calib=16)
        if not sup:
            continue
        m.fit_category(cat, sup, card_for(ds, key, cat), cal)
        st = m.states[cat]
        if post_fit is not None:
            post_fit(st)
        for i in idx:
            s = ds[i]
            o = m.predict(s)
            y.append(int(s.label))
            sc.append(float(o["score"]))
            pv.append(float(st.rsc.image_cal.p_value(o["score_raw"])[0]))
    return np.array(y), np.array(sc), np.array(pv)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="mvtec_ad")
    ap.add_argument("--categories", default="bottle,screw,carpet,transistor,pill,grid")
    ap.add_argument("--max", type=int, default=60)
    ap.add_argument("--out", default=_home("results/hparam_sensitivity.json"))
    a = ap.parse_args()

    bb = CLIPBackbone(device="cuda")
    ds = build_dataset(a.dataset, split="test")
    cats = a.categories.split(",")
    rows: List[Dict[str, Any]] = []

    print("=== memory depth (which ViT blocks feed the bank) ===")
    print("%-22s %8s" % ("layers", "I-AUROC"))
    for d in DEPTHS:
        m = CANVAS(bb, None, use_mllm=False, mem_layers=d)
        y, sc, _ = evaluate(m, ds, a.dataset, cats, a.max)
        auc = roc_auc(y, sc) * 100
        print("%-22s %8.2f" % (str(d), auc))
        rows.append({"sweep": "mem_layers", "value": list(d), "I_AUROC": auc})
        torch.cuda.empty_cache()

    print("\n=== agreement weight w3 (semantic gating strength) ===")
    print("%-22s %8s" % ("w3", "I-AUROC"))
    for w in AGREE:
        m = CANVAS(bb, None, use_mllm=False)
        y, sc, _ = evaluate(m, ds, a.dataset, cats, a.max,
                            post_fit=lambda st, _w=w: st.rsc.w.data.__setitem__(2, float(_w)))
        auc = roc_auc(y, sc) * 100
        print("%-22s %8.2f" % (w, auc))
        rows.append({"sweep": "agreement_w3", "value": w, "I_AUROC": auc})
        torch.cuda.empty_cache()

    print("\n=== conformal level alpha (a DECISION parameter; AUROC cannot see it) ===")
    m = CANVAS(bb, None, use_mllm=False)
    y, sc, pv = evaluate(m, ds, a.dataset, cats, a.max)
    print("%-8s %12s %10s %10s %10s" % ("alpha", "realised FPR", "TPR", "precision", "F1"))
    for al in ALPHAS:
        pred = pv <= al
        tp = int(((pred == 1) & (y == 1)).sum()); fp = int(((pred == 1) & (y == 0)).sum())
        fn = int(((pred == 0) & (y == 1)).sum()); tn = int(((pred == 0) & (y == 0)).sum())
        fpr = fp / max(fp + tn, 1); tpr = tp / max(tp + fn, 1)
        prec = tp / max(tp + fp, 1)
        f1 = 2 * prec * tpr / max(prec + tpr, 1e-9)
        print("%-8.2f %12.4f %10.4f %10.4f %10.4f" % (al, fpr, tpr, prec, f1))
        rows.append({"sweep": "alpha", "value": al, "fpr": fpr, "tpr": tpr,
                     "precision": prec, "f1": f1})
    print("\nThe guarantee is FPR <= alpha on NORMAL data; the realised column is\n"
          "the check that it holds on this test split.\n"
          "NOTE: a conformal p-value fitted on n calibration normals cannot go\n"
          "below 1/(n+1). With n=16 that floor is 0.059, so alpha=0.01 and\n"
          "alpha=0.05 flag NOTHING - not a bug, a hard limit of the calibration\n"
          "budget. Operating at alpha needs n >= 1/alpha - 1 normals.")
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    json.dump(rows, open(a.out, "w"), indent=2)
    print("->", a.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
