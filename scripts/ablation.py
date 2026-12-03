#!/usr/bin/env python3
"""Component ablation: what each of the three parts is actually worth.

Runs the same evaluation loop as the main table, varying one design decision at
a time.  Reports both the per-category protocol and the **unified** protocol
(one score population across every category), because component 3 is expected to
move the second and to leave the first alone - and saying which is which is the
whole point of the table.
"""
from __future__ import annotations
import argparse, json, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
import torch

from canvasad.engine import evaluate_dataset, save
from canvasad.models.backbone import CLIPBackbone
from canvasad.models.canvas import CANVAS

def _home(*parts):
    """Workspace root for results, checkpoints and data: $CANVASAD_HOME, default ./work."""
    import os as _os
    return _os.path.join(_os.environ.get("CANVASAD_HOME", "work"), *parts)



VARIANTS = [
    ("full",            dict()),
    ("no-NPA-memory",   dict(use_residual=False)),                    # semantic stream only
    ("no-semantic",     dict(use_semantic=False)),                    # residual stream only
    ("semantic-in-map", dict(sem_map_weight=0.5, sem_image_weight=0.0)),  # the rejected design
    ("no-agreement",    dict(use_agreement=False)),                   # additive fusion
    ("no-conformal",    dict(use_conformal=False)),                   # raw fused score
    ("NPA-flat-1x1",   dict(wins=(1,))),                             # drop the hierarchy
    ("NPA-single-layer", dict(mem_layers=(-1,))),                     # drop multi-depth
    ("no-deobjectify",  dict(deobj=False)),                           # anchors keep the object dir
    ("no-global-text",  dict(sem_global=0.0)),                        # patch-only semantic head
]

#: variants that only mean anything for the full `canvas` (MLLM) model.  The
#: de-objectification row is the one the CANVAS-L table has to leave as a no-op,
#: because the anchors it modifies exist only to be fed to the LLM.
MLLM_VARIANTS = [
    ("mllm-full",           dict()),
    ("mllm-no-deobjectify", dict(deobj=False)),
    ("mllm-no-gate",        dict(gate_mllm=False)),
    ("mllm-add-mode",       dict(mllm_mode="add")),
    ("mllm-weight-1.0",     dict(mllm_weight=1.0)),
    ("mllm-anchors-off",    dict(k_anchors=0)),
]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", default="mvtec_ad,visa")
    ap.add_argument("--k-shot", type=int, default=4)
    ap.add_argument("--max-per-category", type=int, default=None)
    ap.add_argument("--variants", default=None)
    ap.add_argument("--out", default=_home("results_ablation"))
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--use-mllm", action="store_true",
                    help="ablate the full CANVAS instead of CANVAS-L, using "
                         "MLLM_VARIANTS")
    ap.add_argument("--mllm", default="Qwen/Qwen2.5-VL-7B-Instruct")
    a = ap.parse_args()

    bb = CLIPBackbone(device=a.device)
    mllm = None
    variants = VARIANTS
    if a.use_mllm:
        from canvasad.models.mllm import MLLMReasoner
        mllm = MLLMReasoner(a.mllm, device=a.device)
        variants = MLLM_VARIANTS
    names = a.variants.split(",") if a.variants else [v[0] for v in variants]
    rows = []
    for name, kw in variants:
        if name not in names:
            continue
        for d in a.datasets.split(","):
            print("\n=== {} | {} ===".format(name, d), flush=True)
            m = CANVAS(bb, mllm, use_mllm=a.use_mllm, **kw)
            r = evaluate_dataset(m, d, k_shot=a.k_shot,
                                 max_per_category=a.max_per_category,
                                 progress=lambda s: None)
            r["variant"] = name
            save(r, os.path.join(a.out, name.replace("/", "_"), d + ".json"))
            row = dict(variant=name, dataset=d,
                       I_AUROC=r["mean"].get("I-AUROC"), P_AUROC=r["mean"].get("P-AUROC"),
                       AUPRO=r["mean"].get("AUPRO"),
                       U_AUROC=(r.get("unified") or {}).get("I-AUROC"))
            rows.append(row)
            print("  I-AUROC={:.2f}  P-AUROC={:.2f}  AUPRO={:.2f}  UNIFIED={:.2f}".format(
                row["I_AUROC"] or float("nan"), row["P_AUROC"] or float("nan"),
                row["AUPRO"] or float("nan"), row["U_AUROC"] or float("nan")), flush=True)
            torch.cuda.empty_cache()

    print("\n{:20s} {:10s} {:>9s} {:>9s} {:>8s} {:>9s}".format(
        "variant", "dataset", "I-AUROC", "P-AUROC", "AUPRO", "unified"))
    for r in rows:
        print("{:20s} {:10s} {:9.2f} {:9.2f} {:8.2f} {:9.2f}".format(
            r["variant"], r["dataset"], r["I_AUROC"] or float("nan"),
            r["P_AUROC"] or float("nan"), r["AUPRO"] or float("nan"),
            r["U_AUROC"] or float("nan")))
    os.makedirs(a.out, exist_ok=True)
    with open(os.path.join(a.out, "summary.json"), "w", encoding="utf-8") as fh:
        json.dump(rows, fh, indent=2, default=float)
    return 0


if __name__ == "__main__":
    sys.exit(main())
