#!/usr/bin/env python3
"""Where CANVAS fails, shown rather than summarised.

Two datasets, chosen because they are the model's weakest rows and for opposite
reasons:

  * **MVTec LOCO-AD** (~69 AUROC) - logical anomalies. A patch memory can only
    report "this patch is unusual"; "there are three pushpins in a
    two-compartment box" is a statement about *counts*, and every patch in that
    image is individually normal.
  * **BMAD LiverCT** (~61 AUROC without the LLM) - out-of-distribution imaging
    where CLIP's language prior is measurably harmful and normal liver
    parenchyma varies more between patients than a 4-shot memory can cover.

Writes a figure of the highest-scoring normals (false alarms) and the
lowest-scoring anomalies (misses), with their ground truth, so the failure mode
is visible instead of asserted.
"""
from __future__ import annotations

import argparse, json, os, sys
from typing import Any, Dict, List

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image

from canvasad.data.builder import build_dataset, card_for, support_and_calib
from canvasad.models.backbone import CLIPBackbone
from canvasad.models.canvas import CANVAS


def run(m, ds, key, cat, cap=None):
    idx = [i for i in range(len(ds)) if ds.items[i]["category"] == cat]
    if cap:
        idx = idx[:cap]
    sup, cal = support_and_calib(ds, cat, k_shot=4, n_calib=16)
    m.fit_category(cat, sup, card_for(ds, key, cat), cal)
    out = []
    for i in idx:
        s = ds[i]
        o = m.predict(s)
        out.append({"i": i, "label": int(s.label), "score": float(o["score"]),
                    "map": np.asarray(o["map"], np.float32), "uid": s.uid})
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="docs/figures/failure_cases")
    ap.add_argument("--n", type=int, default=3)
    ap.add_argument("--cap", type=int, default=200)
    a = ap.parse_args()

    bb = CLIPBackbone(device="cuda")
    m = CANVAS(bb, None, use_mllm=False)
    targets = [("mvtec_loco", "pushpins", "logical: a wrong COUNT, every patch normal"),
               ("liverct", "liverct", "out-of-distribution imaging, high normal variance")]

    blocks = []
    notes = []
    for key, cat, why in targets:
        ds = build_dataset(key, split="test")
        if cat not in ds.categories:
            cat = ds.categories[0]
        res = run(m, ds, key, cat, a.cap)
        norms = sorted([r for r in res if r["label"] == 0], key=lambda r: -r["score"])
        anoms = sorted([r for r in res if r["label"] == 1], key=lambda r: r["score"])
        blocks.append({"key": key, "cat": cat, "why": why, "ds": ds,
                       "fp": norms[:a.n], "fn": anoms[:a.n]})
        notes.append({"dataset": key, "category": cat, "why": why,
                      "worst_false_alarms": [{"uid": r["uid"], "score": round(r["score"], 4)}
                                             for r in norms[:a.n]],
                      "worst_misses": [{"uid": r["uid"], "score": round(r["score"], 4)}
                                       for r in anoms[:a.n]]})
        print("%s/%s: top normal score %.3f, bottom anomaly score %.3f"
              % (key, cat, norms[0]["score"] if norms else float("nan"),
                 anoms[0]["score"] if anoms else float("nan")), flush=True)
        torch.cuda.empty_cache()

    ncol = 2 * a.n
    fig, axes = plt.subplots(len(blocks), ncol, figsize=(2.0 * ncol, 2.4 * len(blocks)))
    axes = np.atleast_2d(axes)
    for r, b in enumerate(blocks):
        for c, rec in enumerate(b["fp"] + b["fn"]):
            s = b["ds"][rec["i"]]
            rgb = np.asarray(Image.open(s.meta["path"]).convert("RGB"))
            ax = axes[r, c]
            ax.imshow(rgb)
            hm = np.asarray(Image.fromarray(rec["map"], mode="F")
                            .resize((rgb.shape[1], rgb.shape[0]), Image.BILINEAR))
            ax.imshow((hm - hm.min()) / (np.ptp(hm) + 1e-8), cmap="inferno", alpha=0.55)
            if s.mask is not None and s.mask.max() > 0:
                ax.contour(s.mask, levels=[0.5], colors="lime", linewidths=1.0)
            kind = "false alarm" if c < a.n else "MISS"
            ax.set_title("%s\nscore %.3f" % (kind, rec["score"]), fontsize=7,
                         color=("#b03a2e" if c < a.n else "#1f5fb2"))
            ax.set_xticks([]); ax.set_yticks([])
        axes[r, 0].set_ylabel("{}/{}\n{}".format(b["key"], b["cat"], b["why"]), fontsize=6)
    fig.suptitle("CANVAS-L failure cases: highest-scoring normals (left) and "
                 "lowest-scoring anomalies (right); green = ground truth", fontsize=9)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig("{}.{}".format(a.out, ext), dpi=220, bbox_inches="tight")
    json.dump(notes, open(a.out + ".json", "w"), indent=2)
    print("wrote {}.pdf/.png/.json".format(a.out))
    return 0


if __name__ == "__main__":
    sys.exit(main())
