#!/usr/bin/env python3
"""Qualitative figure: ground truth vs. every method's heat map, side by side.

Three rows chosen to be the cases the numbers argue about rather than easy wins:

  * a **small structural defect** (VisA) - where a blobby patch-text map fails
    and a fine-grained memory residual does not;
  * a **logical anomaly** (MVTec LOCO) - a wrong count / missing part, which no
    purely local method can represent at all;
  * a **medical lesion** (BMAD BrainMRI) - outside CLIP's pre-training
    distribution, where the language prior is measurably harmful.

Also writes, for the same images, the free-text answer of the MLLM in the full
CANVAS variant, so the reader can judge whether the 4.7x slowdown buys
interpretability or just latency.
"""
from __future__ import annotations

import argparse, json, os, sys
from typing import Any, Dict, List, Optional

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image

from canvasad.data.builder import build_dataset, card_for, support_and_calib
from canvasad.models.backbone import CLIPBackbone

METHODS = ["patchcore", "winclip+", "univad", "canvas_l", "canvas"]
PRETTY = {"patchcore": "PatchCore\nCVPR'22", "winclip+": "WinCLIP+\nCVPR'23",
          "univad": "UniVAD\nCVPR'25", "canvas_l": "CANVAS-L\n(ours)",
          "canvas": "CANVAS\n(ours, +LLM)"}


def build(name, bb, mllm, device):
    from canvasad.baselines import BASELINES
    from canvasad.models.canvas import CANVAS
    if name == "canvas_l":
        return CANVAS(bb, None, use_mllm=False)
    if name == "canvas":
        return CANVAS(bb, mllm, use_mllm=True)
    if name == "patchcore":
        return BASELINES.get(name)(bb, device=device)
    if name == "anomalygpt":
        return BASELINES.get(name)(bb, mllm)
    return BASELINES.get(name)(bb)


def pick(ds, key, want_small: bool, n: int = 1) -> List[int]:
    """Anomalous test items, ordered by ground-truth area (small first if asked)."""
    idx = [i for i in range(len(ds)) if ds.items[i]["label"] == 1 and ds.items[i]["masks"]]
    areas = []
    for i in idx:
        m = ds[i].mask
        areas.append((float(m.mean()) if m is not None else 1.0, i))
    areas.sort(key=lambda t: t[0] if want_small else -t[0])
    return [i for _, i in areas[:n]]


def norm01(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    lo, hi = float(np.nanmin(x)), float(np.nanmax(x))
    return (x - lo) / (hi - lo + 1e-8)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--mllm", default="Qwen/Qwen2.5-VL-7B-Instruct")
    ap.add_argument("--out", default="docs/figures/qualitative")
    ap.add_argument("--no-mllm", action="store_true")
    a = ap.parse_args()

    bb = CLIPBackbone(device=a.device)
    mllm = None
    methods = list(METHODS)
    if a.no_mllm:
        methods = [m for m in methods if m != "canvas"]
    else:
        from canvasad.models.mllm import MLLMReasoner
        mllm = MLLMReasoner(a.mllm, device=a.device)

    rows = [("visa", "small structural defect", True),
            ("mvtec_loco", "logical anomaly", False),
            ("brainmri", "medical lesion", False)]

    panels: List[Dict[str, Any]] = []
    reasoning: List[Dict[str, str]] = []
    for key, label, small in rows:
        ds = build_dataset(key, split="test")
        i = pick(ds, key, small, 1)[0]
        smp = ds[i]
        sup, cal = support_and_calib(ds, smp.category, k_shot=4, n_calib=16)
        card = card_for(ds, key, smp.category)
        maps = {}
        for name in methods:
            m = build(name, bb, mllm, a.device)
            m.fit_category(smp.category, sup, card, cal)
            out = m.predict(smp)
            hw = smp.mask.shape if smp.mask is not None else (256, 256)
            hm = np.asarray(Image.fromarray(np.asarray(out["map"], np.float32), mode="F")
                            .resize((hw[1], hw[0]), Image.BILINEAR))
            maps[name] = (norm01(hm), float(out["score"]))
            if name == "canvas" and mllm is not None:
                st = m.states[smp.category]
                o = mllm(smp.canvas, st.card, st.anchors, want_text=True)
                reasoning.append({"dataset": key, "uid": smp.uid, "label": int(smp.label),
                                  "p_anom": round(o.p_anom, 4),
                                  "anchors_used": bool(o.anchors_used),
                                  "text": o.text or ""})
            del m
            torch.cuda.empty_cache()
        panels.append({"key": key, "label": label, "sample": smp, "maps": maps})
        print("  rendered", key, smp.uid, flush=True)

    ncol = 2 + len(methods)
    fig, axes = plt.subplots(len(panels), ncol, figsize=(2.05 * ncol, 2.3 * len(panels)))
    axes = np.atleast_2d(axes)
    for r, p in enumerate(panels):
        smp = p["sample"]
        rgb = np.asarray(Image.open(smp.meta["path"]).convert("RGB"))
        axes[r, 0].imshow(rgb)
        axes[r, 0].set_ylabel("{}\n{}".format(p["key"], p["label"]), fontsize=7)
        if r == 0:
            axes[r, 0].set_title("input", fontsize=8)
        axes[r, 1].imshow(rgb)
        if smp.mask is not None:
            axes[r, 1].imshow(np.ma.masked_where(smp.mask == 0, smp.mask),
                              cmap="autumn", alpha=0.75, vmin=0, vmax=1)
        if r == 0:
            axes[r, 1].set_title("ground truth", fontsize=8)
        for c, name in enumerate(methods, start=2):
            hm, sc = p["maps"][name]
            axes[r, c].imshow(rgb)
            axes[r, c].imshow(hm, cmap="inferno", alpha=0.6)
            axes[r, c].set_xlabel("score {:.3f}".format(sc), fontsize=6)
            if r == 0:
                axes[r, c].set_title(PRETTY.get(name, name), fontsize=8)
    for ax in axes.ravel():
        ax.set_xticks([]); ax.set_yticks([])
    fig.suptitle("Localisation on the cases the numbers argue about "
                 "(4-shot, identical support sets)", fontsize=9)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig("{}.{}".format(a.out, ext), dpi=220, bbox_inches="tight")
    plt.close(fig)
    print("wrote {}.pdf/.png".format(a.out))
    if reasoning:
        with open(a.out + "_reasoning.json", "w", encoding="utf-8") as fh:
            json.dump(reasoning, fh, indent=2, ensure_ascii=False)
        for r in reasoning:
            print("\n[{}] {}  label={}  p_anom={}\n  {}".format(
                r["dataset"], r["uid"], r["label"], r["p_anom"], r["text"][:400]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
