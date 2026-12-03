#!/usr/bin/env python3
"""Per-stream ablation on a few categories: which of R / S / fused is carrying
(or sinking) the score.  Used to tune CANVAS on *training* signal only - the
numbers it prints for a category are read to choose a design, never reported."""
from __future__ import annotations
import argparse, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
import numpy as np, torch

from canvasad.data.builder import build_dataset, card_for, support_and_calib
from canvasad.metrics import roc_auc
from canvasad.models.backbone import CLIPBackbone
from canvasad.models.canvas import CANVAS


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="mvtec_ad")
    ap.add_argument("--categories", default="bottle,screw,carpet,transistor")
    ap.add_argument("--k-shot", type=int, default=4)
    ap.add_argument("--max", type=int, default=80)
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()

    bb = CLIPBackbone(device=a.device)
    m = CANVAS(bb, None, use_mllm=False)
    ds = build_dataset(a.dataset, split="test")
    cats = a.categories.split(",") if a.categories else list(ds.categories)
    by = {c: [] for c in cats}
    for i in range(len(ds)):
        c = ds.items[i]["category"]
        if c in by:
            by[c].append(i)

    print("{:14s} {:>7s} {:>7s} {:>7s} {:>7s} {:>7s} {:>7s}".format(
        "category", "R", "S", "fused", "Rpix", "Spix", "Fpix"))
    agg = {k: [] for k in ("R", "S", "F", "Rp", "Sp", "Fp")}
    for cat in cats:
        idx = by[cat]
        if a.max and len(idx) > a.max:
            lab = np.array([ds.items[i]["label"] for i in idx])
            rng = np.random.default_rng(0)
            keep = []
            for v in (0, 1):
                p = np.flatnonzero(lab == v)
                keep += [idx[j] for j in rng.permutation(p)[:max(a.max * len(p) // len(idx), 1)]]
            idx = sorted(keep)
        sup, cal = support_and_calib(ds, cat, k_shot=a.k_shot, n_calib=16)
        m.fit_category(cat, sup, card_for(ds, a.dataset, cat), cal)
        st = m.states[cat]
        rows, y, pm = [], [], []
        for i in idx:
            s = ds[i]
            f = m._encode(s.canvas)
            rmaps, _ = st.npa.residual(f, out_grid=m.out_grid)
            r = rmaps[0]          # panel 0 carries the localisation granularity
            sem = m.sem(f["patches"], st.t_norm, st.t_anom, int(f["grid"]), out_grid=m.out_grid)
            fu = st.rsc.fuse(r, sem)
            rows.append([float(st.rsc.image_score(x)) for x in (r, sem, fu)])
            y.append(s.label)
            if s.mask is not None:
                from PIL import Image
                g = np.asarray(Image.fromarray(s.mask.astype(np.float32), mode="F")
                               .resize((64, 64), Image.BILINEAR)) > .5
                pm.append((g, r.cpu().numpy(), sem.cpu().numpy(), fu.cpu().numpy()))
        rows = np.array(rows)
        y = np.array(y)
        au = [roc_auc(y, rows[:, j]) * 100 for j in range(3)]
        pix = [float("nan")] * 3
        if pm:
            gt = np.concatenate([x[0].ravel() for x in pm])
            pix = [roc_auc(gt, np.concatenate([x[j + 1].ravel() for x in pm])) * 100
                   for j in range(3)]
        print("{:14s} {:7.1f} {:7.1f} {:7.1f} {:7.1f} {:7.1f} {:7.1f}".format(cat, *au, *pix))
        for k, v in zip(("R", "S", "F", "Rp", "Sp", "Fp"), au + pix):
            agg[k].append(v)
    print("{:14s} {:7.1f} {:7.1f} {:7.1f} {:7.1f} {:7.1f} {:7.1f}".format(
        "MEAN", *[np.nanmean(agg[k]) for k in ("R", "S", "F", "Rp", "Sp", "Fp")]))


if __name__ == "__main__":
    main()
