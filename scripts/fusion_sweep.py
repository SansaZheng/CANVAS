#!/usr/bin/env python3
"""Sweep RSC's four fusion weights on development categories.

The component ablation showed the *dense* semantic map hurting on MVTec-AD while
the *global* CLS-text term helps.  That is consistent with what CLIP actually
provides without training: only the CLS token was ever aligned with text, so a
patch-text map is noisy, whereas the image-level text score is sound.  The
question this sweep answers is whether the dense semantic stream is worth
anything at all, and if so whether it should be **added** (w2) or used purely as
a **gate** through the agreement term (w3).

Weights are chosen on six MVTec development categories and then frozen.
"""
from __future__ import annotations
import argparse, itertools, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
import numpy as np, torch

from canvasad.data.builder import build_dataset, card_for, support_and_calib
from canvasad.metrics import aupro, roc_auc
from canvasad.models.backbone import CLIPBackbone
from canvasad.models.canvas import CANVAS

# (w_residual_in_map, w_semantic_in_map, w_agreement_in_map, w_semantic_on_image_score)
GRID = [
    (0.5, 0.5, 0.25, 0.0),   # the original default
    (1.0, 0.0, 0.00, 0.0),   # residual only  (= the "no-semantic" ablation)
    (1.0, 0.0, 0.50, 0.0),   # + semantic used purely as a spatial gate
    (1.0, 0.4, 0.25, 0.0),   # semantic painted into the map (the rejected design)
    (1.0, 0.0, 0.50, 0.2),   # gate + semantic votes on the image score
    (1.0, 0.0, 0.50, 0.4),
    (1.0, 0.0, 0.50, 0.8),
    (1.0, 0.0, 0.00, 0.4),   # no gate, semantic only votes
]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="mvtec_ad")
    ap.add_argument("--categories", default="bottle,screw,carpet,transistor,pill,grid")
    ap.add_argument("--k-shot", type=int, default=4)
    ap.add_argument("--max", type=int, default=60)
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()

    bb = CLIPBackbone(device=a.device)
    ds = build_dataset(a.dataset, split="test")
    cats = a.categories.split(",")
    by = {c: [] for c in cats}
    for i in range(len(ds)):
        c = ds.items[i]["category"]
        if c in by:
            by[c].append(i)

    # encode once, reuse for every weight setting
    m = CANVAS(bb, None, use_mllm=False)
    cache = {}
    for cat in cats:
        idx = by[cat]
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
        rows = []
        for i in idx:
            s = ds[i]
            f = m._encode(s.canvas)
            rmaps, _ = st.npa.residual(f, out_grid=m.out_grid)
            sem = m.sem(f["patches"], st.t_norm, st.t_anom, int(f["grid"]), out_grid=m.out_grid)
            g = m.sem.global_score(f["global"][0], st.t_norm, st.t_anom)
            gt = None
            if s.mask is not None:
                from PIL import Image
                gt = np.asarray(Image.fromarray(s.mask.astype(np.float32), mode="F")
                                .resize((m.out_grid, m.out_grid), Image.BILINEAR)) > .5
            rows.append((rmaps[0], sem, g, s.label, gt))
        cache[cat] = (st, rows)
        print("  cached", cat, len(rows), flush=True)

    print("\n{:>5s} {:>5s} {:>5s} {:>6s} | {:>8s} {:>8s} {:>8s}".format(
        "w_R", "w_Smap", "w_RS", "w_Simg", "I-AUROC", "P-AUROC", "AUPRO"))
    best = None
    for wr, ws, wrs, wsi in GRID:
        I, P, PRO = [], [], []
        for cat, (st, rows) in cache.items():
            st.rsc.w.data = torch.tensor([wr, ws, wrs, 0.0], device=st.rsc.w.device)
            st.rsc.sem_image_weight = wsi
            sc, ys, masks, maps = [], [], [], []
            for r, sem, g, lab, gt in rows:
                fused = st.rsc.fuse(r, sem)
                zs = (sem - st.rsc.null_s.med) / st.rsc.null_s.iqr
                sc.append(float(st.rsc.image_score(fused, m.top_frac))
                          + wsi * float(st.rsc.image_score(zs, m.top_frac))
                          + m.sem_global * g)
                ys.append(lab)
                if gt is not None:
                    masks.append(gt.astype(np.uint8))
                    maps.append(fused.detach().cpu().numpy())
            I.append(roc_auc(ys, sc) * 100)
            if masks:
                y = np.concatenate([x.ravel() for x in masks])
                p = np.concatenate([x.ravel() for x in maps])
                P.append(roc_auc(y, p) * 100)
                PRO.append(aupro(masks, maps) * 100)
        row = (np.nanmean(I), np.nanmean(P), np.nanmean(PRO))
        print("{:5.2f} {:6.2f} {:5.2f} {:6.2f} | {:8.2f} {:8.2f} {:8.2f}".format(
            wr, ws, wrs, wsi, *row), flush=True)
        score = row[0] + row[2]
        if best is None or score > best[0]:
            best = (score, (wr, ws, wrs, wsi), row)
    print("\nbest by (I-AUROC + AUPRO): w={} -> I={:.2f} P={:.2f} PRO={:.2f}".format(
        best[1], *best[2]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
