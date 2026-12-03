#!/usr/bin/env python3
"""Run any subset of {CANVAS, 11 baselines} x {10 datasets} through one harness.

    python scripts/run_bench.py --methods canvas_l,patchcore,winclip \
                                --datasets mvtec_ad,visa --k-shot 4

Every method sees the same datasets, the same renderer, the same support sets
and the same metric code; results land in ``--out/<method>/<dataset>.json``.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import traceback

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))

import torch

from canvasad.data.builder import SPECS, available, data_root
from canvasad.engine import evaluate_dataset, save

def _home(*parts):
    """Workspace root for results, checkpoints and data: $CANVASAD_HOME, default ./work."""
    import os as _os
    return _os.path.join(_os.environ.get("CANVASAD_HOME", "work"), *parts)



METHOD_HELP = """\
canvas      CANVAS full   (UMC + NPA + RSC + Qwen2.5-VL reasoner)
canvas_l    CANVAS-L      (UMC + NPA + RSC, CLIP semantic stream, no LLM)
patchcore   PatchCore     CVPR'22   full-shot memory bank
winclip     WinCLIP       CVPR'23   zero-shot
winclip+    WinCLIP+      CVPR'23   few-shot
aprilgan    APRIL-GAN     CVPR-W'23
anomalyclip AnomalyCLIP   ICLR'24
anomalygpt  AnomalyGPT    AAAI'24   MLLM
adaclip     AdaCLIP       ECCV'24
aaclip      AA-CLIP       CVPR'25
bayespfl    Bayes-PFL     CVPR'25
univad      UniVAD        CVPR'25   training-free few-shot
cops        CoPS          CVPR'26
anomalyvfm  AnomalyVFM    CVPR'26
"""


def build_method(name: str, args, backbone, mllm):
    from canvasad.baselines import BASELINES
    from canvasad.models.canvas import CANVAS
    kw = dict(out_grid=args.out_grid, top_frac=args.top_frac)
    if name == "canvas":
        m = CANVAS(backbone, mllm, use_mllm=True, k_anchors=args.k_anchors,
                   out_grid=args.out_grid, top_frac=args.top_frac,
                   coreset_ratio=args.coreset)
        if getattr(args, "projector_ckpt", None) and m.projector is not None:
            import glob
            import torch as _t
            # pick the checkpoint whose auxiliary set is NOT the dataset we are
            # about to score, so the projector never sees its own test domain
            cands = sorted(glob.glob(os.path.join(args.projector_ckpt,
                                                  "projector__aux_*.pt")))
            pick = next((c for c in cands
                         if "aux_%s.pt" % getattr(args, "_current_dataset", "") not in c),
                        cands[0] if cands else None)
            if pick:
                m.projector.load_state_dict(_t.load(pick, map_location=backbone.device)["state_dict"])
                print("  loaded projector", os.path.basename(pick), flush=True)
        return m
    if name == "canvas_l":
        return CANVAS(backbone, None, use_mllm=False, k_anchors=args.k_anchors,
                      out_grid=args.out_grid, top_frac=args.top_frac,
                      coreset_ratio=args.coreset, tile=args.tile)
    cls = BASELINES.get(name)
    if name == "patchcore":
        return cls(backbone, device=args.device, **kw)
    if name == "anomalygpt":
        return cls(backbone, mllm, **kw)
    return cls(backbone, **kw)


def main() -> int:
    ap = argparse.ArgumentParser(epilog=METHOD_HELP,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--methods", default="canvas_l")
    ap.add_argument("--datasets", default="mvtec_ad")
    ap.add_argument("--k-shot", type=int, default=4)
    ap.add_argument("--n-calib", type=int, default=16)
    ap.add_argument("--canvas-size", type=int, default=448)
    ap.add_argument("--out-grid", type=int, default=64)
    ap.add_argument("--top-frac", type=float, default=0.01)
    ap.add_argument("--k-anchors", type=int, default=8)
    ap.add_argument("--coreset", type=float, default=0.1)
    ap.add_argument("--tile", type=int, default=1,
                    help="encode t x t crops separately and stitch their patch "
                         "grids, raising effective resolution t-fold. Default 1: "
                         "t=2 helps VisA and hurts MVTec-AD, and we have no "
                         "label-free rule for choosing it (docs/sweep_results.md)")
    ap.add_argument("--arch", default="ViT-L-14-336-quickgelu")
    ap.add_argument("--pretrained", default="openai")
    ap.add_argument("--mllm", default="Qwen/Qwen2.5-VL-3B-Instruct")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--max-per-category", type=int, default=None)
    ap.add_argument("--categories", default=None)
    ap.add_argument("--no-pro", action="store_true")
    ap.add_argument("--full-shot-methods", default="patchcore",
                    help="comma list of methods that use the WHOLE normal pool "
                         "regardless of --k-shot. PatchCore is full-shot by "
                         "definition, so it is the default; pass an empty string "
                         "to put it on the same k-shot budget as everything else "
                         "(which is what the shot-scaling study does).")
    ap.add_argument("--projector-ckpt", default=None,
                    help="directory holding projector__aux_<name>.pt; loads the "
                         "checkpoint NOT trained on the dataset being scored")
    ap.add_argument("--seed", type=int, default=0,
                    help="draws the k-shot support set and the calibration set; "
                         "every method sees the same draw for a given seed")
    ap.add_argument("--backbone", default="clip", choices=["clip", "dinov2"],
                    help="dinov2 swaps the vision tower for a self-supervised one "
                         "with no text space, to test whether the gains come from "
                         "CLIP's features or from the framework")
    ap.add_argument("--out", default=_home("results"))
    ap.add_argument("--ckpt-dir", default=_home("ckpt"),
                    help="load <method>__aux_<AUX>.pt for auxiliary-trained methods")
    ap.add_argument("--aux", default="mvtec_ad",
                    help="which auxiliary-trained checkpoint to use; a dataset is "
                         "automatically switched to the OTHER checkpoint when it "
                         "equals --aux, so no method is evaluated on its own training set")
    ap.add_argument("--aux-alt", default="visa")
    ap.add_argument("--tag", default="")
    ap.add_argument("--conformal-wrap", action="store_true",
                    help="give every baseline the same per-category conformal "
                         "calibration CANVAS uses (same held-out normals, same "
                         "calibrator); a full-shot method then holds those normals "
                         "out of its memory. `score_raw` keeps the uncalibrated score.")
    args = ap.parse_args()

    methods = [m.strip() for m in args.methods.split(",") if m.strip()]
    datasets = [d.strip() for d in args.datasets.split(",") if d.strip()]
    cats = args.categories.split(",") if args.categories else None
    have = available()
    print("data root :", data_root())
    print("available :", {k: v for k, v in have.items()})
    missing = [d for d in datasets if not have.get(d)]
    if missing:
        print("!! not on disk, skipping:", missing)
        datasets = [d for d in datasets if d not in missing]

    if args.backbone == "dinov2":
        from canvasad.models.backbone import DINOv2Backbone
        print("loading backbone DINOv2", args.arch, flush=True)
        backbone = DINOv2Backbone(args.arch, device=args.device)
    else:
        from canvasad.models.backbone import CLIPBackbone
        print("loading backbone", args.arch, args.pretrained, flush=True)
        backbone = CLIPBackbone(args.arch, args.pretrained, device=args.device)
    print("  embed_dim={} grid={} layers={}".format(
        backbone.embed_dim, backbone.grid, backbone.layers), flush=True)

    mllm = None
    if any(m in ("canvas", "anomalygpt") for m in methods):
        from canvasad.models.mllm import MLLMReasoner
        print("loading MLLM", args.mllm, flush=True)
        mllm = MLLMReasoner(args.mllm, device=args.device)
        print("  hidden={}".format(mllm.hidden), flush=True)

    for m in methods:
        for d in datasets:
            tag = "{}{}".format(d, args.tag)
            print("\n=== {} on {} ===".format(m, d), flush=True)
            try:
                model = build_method(m, args, backbone, mllm)
                aux_used = None
                if getattr(model, "needs_training", False):
                    # never evaluate a method on the dataset it was trained on
                    aux = args.aux_alt if d == args.aux else args.aux
                    path = os.path.join(args.ckpt_dir, "{}__aux_{}.pt".format(m, aux))
                    if os.path.exists(path):
                        from canvasad.engine.train_baselines import load_ckpt
                        load_ckpt(model, path)
                        aux_used = aux
                        print("  loaded checkpoint (aux={})".format(aux), flush=True)
                    else:
                        print("  !! no checkpoint at {} - running UNTRAINED".format(path),
                              flush=True)
                full_shot = [x.strip() for x in args.full_shot_methods.split(",") if x.strip()]
                wrapped = args.conformal_wrap and m not in ("canvas", "canvas_l")
                if wrapped:
                    from canvasad.baselines.conformal_wrap import ConformalWrapped
                    model = ConformalWrapped(model)
                res = evaluate_dataset(
                    model, d, k_shot=(-1 if m in full_shot else args.k_shot),
                    n_calib=args.n_calib, canvas_size=args.canvas_size,
                    categories=cats, max_per_category=args.max_per_category,
                    with_pro=not args.no_pro, seed=args.seed,
                    calib_holdout_k=(args.k_shot if wrapped else 0),
                    progress=lambda s: print(s, flush=True))
                res["method"] = m
                res["aux_train"] = aux_used
                res["backbone"] = args.backbone
                res["seed"] = args.seed
                # Record the configuration IN the result. Without this the only
                # way to know what produced a number is to guess from argparse
                # defaults, which is how a coreset setting went unverified for
                # an entire results table.
                res["config"] = {
                    "k_shot": args.k_shot, "n_calib": args.n_calib,
                    "coreset": args.coreset, "arch": args.arch,
                    "pretrained": args.pretrained, "canvas_size": args.canvas_size,
                    "out_grid": args.out_grid, "top_frac": args.top_frac,
                    "k_anchors": args.k_anchors, "tile": args.tile,
                    "mllm": getattr(args, "mllm", None),
                    "projector_ckpt": getattr(args, "projector_ckpt", None),
                }
                res["full_shot"] = m in full_shot
                res["conformal_wrap"] = bool(wrapped)
                save(res, os.path.join(args.out, m, tag + ".json"))
                print("  MEAN " + "  ".join("{}={:.2f}".format(k, v)
                                            for k, v in res["mean"].items()), flush=True)
                if "unified" in res:
                    print("  UNIFIED " + "  ".join("{}={:.2f}".format(k, v)
                                                   for k, v in res["unified"].items()), flush=True)
                print("  ->", os.path.join(args.out, m, tag + ".json"), flush=True)
            except Exception:
                traceback.print_exc()
                print("!! failed:", m, d, flush=True)
            finally:
                torch.cuda.empty_cache()
    return 0


if __name__ == "__main__":
    sys.exit(main())
