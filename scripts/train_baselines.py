#!/usr/bin/env python3
"""Train the baselines that require auxiliary data, then save checkpoints.

    python scripts/train_baselines.py --methods aprilgan,anomalyclip,adaclip \
        --aux mvtec_ad --out $CANVASAD_HOME/ckpt

Protocol (the one these papers themselves use): a model trained on ``--aux`` is
only ever evaluated on datasets *other* than ``--aux``.  Train once on MVTec-AD
for the VisA/MPDD/BTAD/... column and once on VisA for the MVTec-AD column.
"""
from __future__ import annotations

import argparse, json, os, sys, traceback
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
import torch

from canvasad.baselines import BASELINES
from canvasad.engine.train_baselines import save_ckpt, train_baseline
from canvasad.models.backbone import CLIPBackbone

def _home(*parts):
    """Workspace root for results, checkpoints and data: $CANVASAD_HOME, default ./work."""
    import os as _os
    return _os.path.join(_os.environ.get("CANVASAD_HOME", "work"), *parts)



TRAINABLE = ["aprilgan", "anomalyclip", "adaclip", "aaclip", "bayespfl", "cops"]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--methods", default=",".join(TRAINABLE))
    ap.add_argument("--aux", default="mvtec_ad")
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--arch", default="ViT-L-14-336-quickgelu")
    ap.add_argument("--out", default=_home("ckpt"))
    args = ap.parse_args()

    bb = CLIPBackbone(args.arch, "openai", device=args.device)
    report = {}
    for name in [m.strip() for m in args.methods.split(",") if m.strip()]:
        print("\n=== training {} on {} ===".format(name, args.aux), flush=True)
        try:
            model = BASELINES.get(name)(bb)
            meta = train_baseline(model, args.aux, epochs=args.epochs, lr=args.lr,
                                  device=args.device, progress=lambda s: print(s, flush=True))
            path = os.path.join(args.out, "{}__aux_{}.pt".format(name, args.aux))
            save_ckpt(model, path, {**meta, "method": name, "arch": args.arch})
            report[name] = {**meta, "ckpt": path}
            print("  saved", path, flush=True)
        except Exception:
            traceback.print_exc()
            report[name] = {"trained": False, "error": True}
        finally:
            torch.cuda.empty_cache()
    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, "train_report__{}.json".format(args.aux)),
              "w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=2, default=float)
    print("\n" + json.dumps(report, indent=2, default=float))
    return 0


if __name__ == "__main__":
    sys.exit(main())
