#!/usr/bin/env python3
"""Cost table: trainable parameters, throughput and peak memory per method.

A detector that wins by 0.5 AUROC while being 20x slower is a different
proposition from one that wins for free, and neither the accuracy tables nor the
paper prose say which is which.  Everything is measured in this process, on the
same images, with the same warm-up.
"""
from __future__ import annotations
import argparse, os, sys, time
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
import numpy as np, torch

from canvasad.baselines import BASELINES
from canvasad.data.builder import build_dataset, card_for, support_and_calib
from canvasad.models.backbone import CLIPBackbone
from canvasad.models.canvas import CANVAS

ORDER = ["patchcore", "winclip", "winclip+", "aprilgan", "anomalyclip", "adaclip",
         "aaclip", "bayespfl", "univad", "cops", "anomalyvfm", "canvas_l", "canvas"]


def trainable(model) -> int:
    frozen = set()
    bb = getattr(model, "bb", None)
    if bb is not None:
        frozen |= {id(p) for p in bb.parameters()}
    ml = getattr(model, "mllm", None)
    if ml is not None and hasattr(ml, "model"):
        frozen |= {id(p) for p in ml.model.parameters()}
    return sum(p.numel() for p in model.parameters()
               if p.requires_grad and id(p) not in frozen)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="mvtec_ad")
    ap.add_argument("--category", default="bottle")
    ap.add_argument("--n", type=int, default=30)
    ap.add_argument("--methods", default=",".join(ORDER))
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()

    bb = CLIPBackbone(device=a.device)
    ds = build_dataset(a.dataset, split="test", categories=[a.category])
    sup, cal = support_and_calib(ds, a.category, k_shot=4, n_calib=8)
    card = card_for(ds, a.dataset, a.category)
    samples = [ds[i] for i in range(min(a.n, len(ds)))]

    mllm = None
    names = [m.strip() for m in a.methods.split(",") if m.strip()]
    if any(n in ("canvas", "anomalygpt") for n in names):
        from canvasad.models.mllm import MLLMReasoner
        mllm = MLLMReasoner(device=a.device)

    print("{:13s} {:>10s} {:>9s} {:>9s} {:>8s} {:>7s}".format(
        "method", "trainable", "fit (s)", "img/s", "peak GB", "shots"))
    for name in names:
        try:
            if name == "canvas_l":
                model = CANVAS(bb, None, use_mllm=False)
            elif name == "canvas":
                model = CANVAS(bb, mllm, use_mllm=True)
            elif name == "patchcore":
                model = BASELINES.get(name)(bb, device=a.device)
            elif name == "anomalygpt":
                model = BASELINES.get(name)(bb, mllm)
            else:
                model = BASELINES.get(name)(bb)
            shots = getattr(model, "needs_shots", 4)
            pool = sup if shots >= 0 else [
                __import__("canvasad.data.builder", fromlist=["x"])._load_canvas(ds, p)
                for p in ds.normal_pool(a.category)[:64]]
            torch.cuda.reset_peak_memory_stats()
            t0 = time.time()
            model.fit_category(a.category, pool, card, cal)
            fit_s = time.time() - t0
            model.predict(samples[0])                       # warm-up
            torch.cuda.synchronize()
            t0 = time.time()
            for s in samples:
                model.predict(s)
            torch.cuda.synchronize()
            ips = len(samples) / (time.time() - t0)
            peak = torch.cuda.max_memory_allocated() / 1e9
            print("{:13s} {:10,d} {:9.1f} {:9.2f} {:8.2f} {:>7s}".format(
                name, trainable(model), fit_s, ips, peak,
                "all" if shots < 0 else str(shots)), flush=True)
        except Exception as e:
            print("{:13s} ERROR {}: {}".format(name, type(e).__name__, str(e)[:60]), flush=True)
        finally:
            torch.cuda.empty_cache()
    return 0


if __name__ == "__main__":
    sys.exit(main())
