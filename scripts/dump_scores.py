#!/usr/bin/env python3
"""One GPU pass that moves ALL calibration research onto CPU.

A conformal calibration draw is just a re-partition of already-computed scores,
so there is no reason to re-run inference per draw.  We therefore score the
ENTIRE train/good pool once, not the 16 images one draw happens to select.
Offline, drawing 1000 calibration sets of size n from `pool` costs nothing,
which is what turns a 5-seed estimate into a properly marginalised one.

The k-shot support set is held FIXED at seed 0 and excluded from `pool`, so the
resampling marginalises over the calibration draw only.  That is the draw the
conformal guarantee is stated over; varying the support set as well would
change the detector, not the calibration.

Dumped per dataset/category:
  support   : identifiers of the k fixed support items (excluded from pool)
  pool      : raw scores of every remaining train/good normal
  test      : [raw score, label] for every test image, normals and anomalies

Labels are for EVALUATION ONLY - a calibration method may read test scores but
never test labels.
"""
import argparse, dataclasses, json, os, sys, traceback
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
import numpy as np

from canvasad.data.builder import (build_dataset, card_for, support_and_calib,
                                   _load_canvas)
from canvasad.models.backbone import CLIPBackbone
from canvasad.models.canvas import CANVAS
from canvasad.registry import BASELINES
import canvasad.baselines  # noqa: F401

ap = argparse.ArgumentParser()
ap.add_argument("--scorer", required=True)
ap.add_argument("--datasets", default="mvtec_ad,mvtec_loco,mpdd,btad,ksdd2,ped2,brainmri,liverct,resc")
ap.add_argument("--k-shot", type=int, default=4)
ap.add_argument("--seed", type=int, default=0, help="fixes the SUPPORT set only")
ap.add_argument("--max-pool", type=int, default=300,
                help="cap train-pool scoring; we only ever draw n<=100 from it")
ap.add_argument("--out", required=True)
a = ap.parse_args()

bb = CLIPBackbone("ViT-L-14-336-quickgelu", "openai", device="cuda")


def build(name):
    if name == "canvas_l":
        return CANVAS(bb, None, use_mllm=False, coreset_ratio=0.1)
    cls = BASELINES.get(name)
    return cls(bb, device="cuda") if name == "patchcore" else cls(bb)


KEY = "score_raw" if a.scorer == "canvas_l" else "score"
out, failed = {}, []
for key in [d.strip() for d in a.datasets.split(",") if d.strip()]:
    ds = build_dataset(key, split="test", canvas_size=448)
    model = build(a.scorer)
    per = {}
    for cat in ds.categories:
        try:
            pool = list(ds.normal_pool(cat))
            if not pool:
                continue
            # same permutation support_and_calib uses, so the support set is
            # byte-identical to every other experiment at this seed
            rng = np.random.default_rng(a.seed)
            order = rng.permutation(len(pool))
            k = min(a.k_shot, len(pool))
            sup_ix = list(order[:k])
            rest_ix = list(order[k:k + a.max_pool])
            sup = [_load_canvas(ds, pool[i]) for i in sup_ix]
            if not sup:
                continue
            model.fit_category(cat, sup, card_for(ds, key, cat), ())

            idx = [i for i in range(len(ds)) if ds[i].category == cat]
            if not idx:
                continue
            proto = ds[idx[0]]

            def raw(c):
                s = dataclasses.replace(proto, canvas=c, label=0, mask=None)
                return float(model.predict(s)[KEY])

            pool_s = [raw(_load_canvas(ds, pool[i])) for i in rest_ix]
            rows = [[float(model.predict(ds[i])[KEY]), int(ds[i].label)] for i in idx]
            per[cat] = {"support": [str(pool[i]) for i in sup_ix],
                        "pool": pool_s, "test": rows}
            n_pos = sum(r[1] for r in rows)
            print(f"  {key}/{cat}: pool {len(pool_s)}, test {len(rows)} "
                  f"({n_pos} anom, {len(rows)-n_pos} normal)", flush=True)
        except Exception:
            failed.append(f"{key}/{cat}")
            print(f"  {key}/{cat}: FAILED\n{traceback.format_exc()}", flush=True)
    out[key] = per
    json.dump({"_failed": failed, "_scorer": a.scorer, "_support_seed": a.seed,
               "_k_shot": a.k_shot, "_score_key": KEY, "data": out},
              open(a.out, "w"))
    print(f"[done] {key}", flush=True)
if failed:
    print(f"[dump] {len(failed)} categories FAILED: {', '.join(failed)}", flush=True)
    sys.exit(3)
print("wrote", a.out)
