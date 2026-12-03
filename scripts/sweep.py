#!/usr/bin/env python3
"""Design sweep for CANVAS's two frozen-path hyper-parameters.

Run on a fixed set of *development* categories; the chosen configuration is then
frozen and applied unchanged to all ten datasets.  Printing this table is how we
avoid picking numbers by intuition."""
from __future__ import annotations
import argparse, itertools, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
import numpy as np, torch

from canvasad.data.builder import build_dataset, card_for, support_and_calib
from canvasad.metrics import roc_auc
from canvasad.models.backbone import CLIPBackbone
from canvasad.models.canvas import CANVAS

CFGS = [
    dict(name="mem[-1] w1",        mem_layers=(-1,),      wins=(1,),       sem_global=1.0),
    dict(name="mem[-1] w12",       mem_layers=(-1,),      wins=(1, 2),     sem_global=1.0),
    dict(name="mem[-2,-1] w1",     mem_layers=(-2, -1),   wins=(1,),       sem_global=1.0),
    dict(name="mem[-2,-1] w12",    mem_layers=(-2, -1),   wins=(1, 2),     sem_global=1.0),
    dict(name="mem[-2,-1] w124",   mem_layers=(-2, -1),   wins=(1, 2, 4),  sem_global=1.0),
    dict(name="mem[-3,-2,-1] w12", mem_layers=(-3, -2, -1), wins=(1, 2),   sem_global=1.0),
    dict(name="mem[-2,-1] w12 g0", mem_layers=(-2, -1),   wins=(1, 2),     sem_global=0.0),
    dict(name="mem[-2,-1] w12 g3", mem_layers=(-2, -1),   wins=(1, 2),     sem_global=3.0),
    dict(name="mem[-3,-2,-1] w124", mem_layers=(-3, -2, -1), wins=(1, 2, 4), sem_global=1.0),
    dict(name="mem[-4..-1] w124",  mem_layers=(-4, -3, -2, -1), wins=(1, 2, 4), sem_global=1.0),
]


def run(bb, cfg, ds, key, cats, by, k_shot, mx):
    m = CANVAS(bb, None, use_mllm=False, mem_layers=cfg["mem_layers"],
               wins=cfg["wins"], sem_global=cfg["sem_global"])
    outs = {k: [] for k in ("R", "S", "F", "Fp")}
    for cat in cats:
        idx = by[cat]
        lab = np.array([ds.items[i]["label"] for i in idx])
        rng = np.random.default_rng(0)
        keep = []
        for v in (0, 1):
            p = np.flatnonzero(lab == v)
            keep += [idx[j] for j in rng.permutation(p)[:max(mx * len(p) // len(idx), 1)]]
        idx = sorted(keep)
        sup, cal = support_and_calib(ds, cat, k_shot=k_shot, n_calib=16)
        m.fit_category(cat, sup, card_for(ds, key, cat), cal)
        st = m.states[cat]
        rows, y, pm = [], [], []
        for i in idx:
            s = ds[i]
            f = m._encode(s.canvas)
            rmaps, _ = st.npa.residual(f, out_grid=m.out_grid)
            r = rmaps[0]          # panel 0 carries the localisation granularity
            se = m.sem(f["patches"], st.t_norm, st.t_anom, int(f["grid"]),
                       out_grid=m.out_grid, global_emb=f["global"][0])
            fu = st.rsc.fuse(r, se)
            rows.append([float(st.rsc.image_score(x)) for x in (r, se, fu)])
            y.append(s.label)
            if s.mask is not None:
                from PIL import Image
                g = np.asarray(Image.fromarray(s.mask.astype(np.float32), mode="F")
                               .resize((64, 64), Image.BILINEAR)) > .5
                pm.append((g, fu.cpu().numpy()))
        rows, y = np.array(rows), np.array(y)
        for j, k in enumerate(("R", "S", "F")):
            outs[k].append(roc_auc(y, rows[:, j]) * 100)
        if pm:
            outs["Fp"].append(roc_auc(np.concatenate([x[0].ravel() for x in pm]),
                                      np.concatenate([x[1].ravel() for x in pm])) * 100)
    return [np.nanmean(outs[k]) for k in ("R", "S", "F", "Fp")]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="mvtec_ad")
    ap.add_argument("--categories", default="bottle,screw,carpet,transistor,pill,grid")
    ap.add_argument("--k-shot", type=int, default=4)
    ap.add_argument("--max", type=int, default=60)
    ap.add_argument("--cfgs", default=None, help="comma-separated indices into CFGS")
    a = ap.parse_args()
    bb = CLIPBackbone(device="cuda")
    ds = build_dataset(a.dataset, split="test")
    cats = a.categories.split(",")
    by = {c: [] for c in cats}
    for i in range(len(ds)):
        c = ds.items[i]["category"]
        if c in by:
            by[c].append(i)
    print("{:24s} {:>7s} {:>7s} {:>7s} {:>7s}".format("config", "R", "S", "fused", "F-pix"))
    sel = [int(i) for i in a.cfgs.split(",")] if a.cfgs else range(len(CFGS))
    for cfg in [CFGS[i] for i in sel]:
        r = run(bb, cfg, ds, a.dataset, cats, by, a.k_shot, a.max)
        print("{:24s} {:7.1f} {:7.1f} {:7.1f} {:7.1f}".format(cfg["name"], *r), flush=True)


if __name__ == "__main__":
    main()
