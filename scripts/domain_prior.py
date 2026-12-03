#!/usr/bin/env python3
"""Can we tell, from NORMAL data alone, whether CLIP understands this domain?

The medical ablation showed the semantic stream helping on industrial images and
on retinal OCT while *hurting* on abdominal CT and brain MRI - CLIP simply has no
useful prior for those. A per-dataset switch tuned on test labels would be
cheating, so the question is whether the same call can be made from the k-shot
normal pool that CANVAS already has.

The statistic: run the global CLS-vs-text score on the calibration **normals**.
If CLIP reads the domain at all, it should place them confidently on the
"normal" side, so the score sits well below 0.5. If CLIP is blind to the domain,
its verdict on a normal image is a coin flip and the score sits at 0.5.

    decisiveness = 0.5 - median_over_normals( g )

Large and positive  -> CLIP knows what it is looking at, trust the semantic stream.
Near zero           -> CLIP is guessing, and the ablation says its opinion costs
                       up to 6.6 AUROC.

This script only prints the statistic next to the measured effect; it does not
change the model. Wiring it in is only justified if the two line up.
"""
from __future__ import annotations
import argparse, json, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
import numpy as np, torch

from canvasad.data.builder import build_dataset, card_for, support_and_calib
from canvasad.models.backbone import CLIPBackbone
from canvasad.models.canvas import CANVAS

def _home(*parts):
    """Workspace root for results, checkpoints and data: $CANVASAD_HOME, default ./work."""
    import os as _os
    return _os.path.join(_os.environ.get("CANVASAD_HOME", "work"), *parts)



#: full - no-semantic image AUROC, from the two ablations already run
MEASURED = {"mvtec_ad": +0.36, "visa": +0.26, "resc": +1.16,
            "brainmri": -3.83, "liverct": -6.58}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", default="mvtec_ad,visa,resc,brainmri,liverct")
    ap.add_argument("--k-shot", type=int, default=4)
    ap.add_argument("--n-calib", type=int, default=16)
    ap.add_argument("--out", default=_home("results/domain_prior.json"))
    a = ap.parse_args()

    bb = CLIPBackbone(device="cuda")
    m = CANVAS(bb, None, use_mllm=False)
    rows = []
    print("%-11s %8s %8s   %10s" % ("dataset", "median g", "decisive", "measured Δ"))
    for key in a.datasets.split(","):
        ds = build_dataset(key, split="test")
        gs = []
        for cat in ds.categories:
            sup, cal = support_and_calib(ds, cat, k_shot=a.k_shot, n_calib=a.n_calib)
            if not sup:
                continue
            card = card_for(ds, key, cat)
            t_n, t_a = m._prompt_embeddings(card)
            for c in (cal or sup):
                f = m._encode(c)
                gs.append(m.sem.global_score(f["global"][0], t_n, t_a))
        med = float(np.median(gs)) if gs else float("nan")
        dec = 0.5 - med
        rows.append({"dataset": key, "median_g": med, "decisiveness": dec,
                     "measured_delta": MEASURED.get(key)})
        print("%-11s %8.3f %8.3f   %+10s" % (
            key, med, dec, MEASURED.get(key, "?")))
    ok = [r for r in rows if r["measured_delta"] is not None]
    if len(ok) > 2:
        x = np.array([r["decisiveness"] for r in ok])
        y = np.array([r["measured_delta"] for r in ok])
        r = float(np.corrcoef(x, y)[0, 1])
        print("\nPearson r(decisiveness, measured benefit) = %.3f over %d datasets" % (r, len(ok)))
        print("a usable gate needs this strongly positive AND the sign to separate "
              "the two groups; anything else and the statistic is not the story.")
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    json.dump(rows, open(a.out, "w"), indent=2)
    return 0


if __name__ == "__main__":
    sys.exit(main())
