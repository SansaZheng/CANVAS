#!/usr/bin/env python3
"""Train CANVAS's AnchorProjector under the auxiliary-dataset protocol.

Why this script has to exist: the projector is what turns NPA's memory
centroids into the K soft tokens spliced into the LLM prompt, and until now it
was **never trained**. It was constructed per category inside `fit_category`
and stored in a plain dict, so PyTorch never registered it and no optimiser
ever saw it — every `canvas` number reported so far used a *random* projection
into the LLM's embedding space. That is the single biggest confound in the
claim "a frozen MLLM contributes −0.22 AUROC": an untrained adaptor is not a
fair test of the idea.

Protocol matches the trained baselines exactly: fit on one auxiliary dataset,
evaluate everywhere else; the auxiliary set for MVTec-AD's own column is VisA,
so no model is ever scored on its training distribution.

Only the projector receives gradients. The vision tower, the LLM and the memory
are frozen; the loss is binary cross-entropy on the LLM's Yes/No answer logits,
which is exactly the quantity `p_anom` is read from at test time — so the thing
being optimised is the thing being used.
"""
from __future__ import annotations

import argparse, json, os, sys, time
from typing import Any, Dict, List

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
import numpy as np
import torch
import torch.nn.functional as F

from canvasad.data.builder import build_dataset, card_for, support_and_calib
from canvasad.models.backbone import CLIPBackbone
from canvasad.models.canvas import CANVAS
from canvasad.models.mllm import MLLMReasoner

def _home(*parts):
    """Workspace root for results, checkpoints and data: $CANVASAD_HOME, default ./work."""
    import os as _os
    return _os.path.join(_os.environ.get("CANVASAD_HOME", "work"), *parts)




def answer_logits(mllm: MLLMReasoner, canvas: np.ndarray, card: str,
                  anchors: torch.Tensor) -> torch.Tensor:
    """Differentiable [logit_no, logit_yes] for the first answer token.

    Mirrors MLLMReasoner.__call__'s scoring path, but keeps the graph so the
    gradient can reach `anchors`.
    """
    images = [canvas[i] for i in range(canvas.shape[0])]
    inputs = mllm._build(images, card)
    pos = None
    if anchors is not None:
        inputs2, pos = mllm._splice_anchors(inputs, anchors.shape[0])
        if pos is not None:
            inputs = inputs2
    handle = mllm._anchor_hook(pos, anchors) if pos is not None else None
    try:
        out = mllm.model(**inputs)
    finally:
        if handle is not None:
            handle.remove()
    # match the scoring path exactly: logsumexp over every spelling of yes / no,
    # not a single token id - otherwise training optimises a different quantity
    # from the one `p_anom` is read from at test time
    last = out.logits[0, -1].float()
    return torch.stack([torch.logsumexp(last[mllm.no_ids], 0),
                        torch.logsumexp(last[mllm.yes_ids], 0)])


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--aux", default="mvtec_ad", help="dataset to train on")
    ap.add_argument("--out", default=_home("ckpt"))
    ap.add_argument("--mllm", default="Qwen/Qwen2.5-VL-7B-Instruct")
    ap.add_argument("--k-shot", type=int, default=4)
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--per-category", type=int, default=40,
                    help="training images per category (balanced normal/anomalous)")
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()

    bb = CLIPBackbone(device=a.device)
    mllm = MLLMReasoner(a.mllm, device=a.device)
    model = CANVAS(bb, mllm, use_mllm=True)
    proj = model.projector
    assert proj is not None, "no projector: CANVAS was built without the MLLM"
    n_par = sum(p.numel() for p in proj.parameters())
    print("training AnchorProjector: %d parameters (%.2f M)" % (n_par, n_par / 1e6), flush=True)
    for p in proj.parameters():
        p.requires_grad_(True)
    opt = torch.optim.AdamW(proj.parameters(), lr=a.lr, weight_decay=1e-4)

    ds = build_dataset(a.aux, split="test")
    rng = np.random.default_rng(0)
    plan: List[Dict[str, Any]] = []
    for cat in ds.categories:
        idx = [i for i in range(len(ds)) if ds.items[i]["category"] == cat]
        lab = np.array([ds.items[i]["label"] for i in idx])
        keep: List[int] = []
        for v in (0, 1):
            pos = np.flatnonzero(lab == v)
            if pos.size:
                keep += [idx[j] for j in rng.permutation(pos)[: a.per_category // 2]]
        if keep:
            plan.append({"cat": cat, "idx": sorted(keep)})
    print("categories=%d  images=%d" % (len(plan), sum(len(p["idx"]) for p in plan)), flush=True)

    step, t0 = 0, time.time()
    for ep in range(a.epochs):
        losses, correct, total = [], 0, 0
        for blk in plan:
            cat = blk["cat"]
            sup, cal = support_and_calib(ds, cat, k_shot=a.k_shot, n_calib=16)
            if not sup:
                continue
            card = card_for(ds, a.aux, cat)
            with torch.no_grad():
                model.fit_category(cat, sup, card, cal)
            st = model.states[cat]
            # rebuild anchors WITH grad (fit_category ran under no_grad)
            t_norm, _ = model._prompt_embeddings(card)
            opt.zero_grad(set_to_none=True)
            for n, i in enumerate(blk["idx"]):
                smp = ds[i]
                anchors = st.npa.soft_tokens(object_dir=t_norm)
                lg = answer_logits(mllm, smp.canvas, st.card, anchors)
                y = torch.tensor(float(smp.label), device=lg.device)
                loss = F.binary_cross_entropy_with_logits(lg[1] - lg[0], y) / a.grad_accum
                loss.backward()
                losses.append(float(loss) * a.grad_accum)
                correct += int((float(lg[1] - lg[0]) > 0) == bool(smp.label))
                total += 1
                if (n + 1) % a.grad_accum == 0:
                    torch.nn.utils.clip_grad_norm_(proj.parameters(), 1.0)
                    opt.step()
                    opt.zero_grad(set_to_none=True)
                    step += 1
            opt.step()
            opt.zero_grad(set_to_none=True)
            print("  [%s] cat=%-18s loss=%.4f acc=%.3f  %.0fs"
                  % (a.aux, cat, float(np.mean(losses[-len(blk["idx"]):])),
                     correct / max(total, 1), time.time() - t0), flush=True)
        print("epoch %d: loss=%.4f acc=%.3f over %d images"
              % (ep, float(np.mean(losses)), correct / max(total, 1), total), flush=True)

    os.makedirs(a.out, exist_ok=True)
    ck = os.path.join(a.out, "projector__aux_%s.pt" % a.aux)
    torch.save({"state_dict": proj.state_dict(), "aux": a.aux, "k": model.k_anchors,
                "llm": a.mllm, "n_params": n_par}, ck)
    json.dump({"aux": a.aux, "final_loss": float(np.mean(losses)),
               "train_acc": correct / max(total, 1), "images": total,
               "n_params": n_par, "steps": step},
              open(os.path.join(a.out, "projector_report__%s.json" % a.aux), "w"), indent=2)
    print("->", ck)
    return 0


if __name__ == "__main__":
    sys.exit(main())
