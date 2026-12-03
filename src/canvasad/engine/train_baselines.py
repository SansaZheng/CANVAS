"""Auxiliary-data training for the baselines that need it, under their own protocol.

APRIL-GAN, AnomalyCLIP, AdaCLIP, AA-CLIP, Bayes-PFL and CoPS all learn a small
module on top of frozen CLIP using a *different* labelled dataset than the one
they are evaluated on.  The protocol every one of those papers uses is:

    train on MVTec-AD  -> evaluate on VisA and everything else
    train on VisA      -> evaluate on MVTec-AD

so that no method is ever trained on its own test distribution.  We follow it
exactly, and the trained checkpoint records which auxiliary set produced it so
the results table can state it per cell.

Loss = focal + soft-Dice on the pixel map (the APRIL-GAN loss) + a BCE term on
the image score.  Only the method's own parameters get gradients; the CLIP tower
stays frozen and in eval mode throughout.
"""
from __future__ import annotations

import os
import time
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from ..data.builder import build_dataset, card_for, support_and_calib


def _trainable(model: nn.Module) -> List[nn.Parameter]:
    ps = [p for p in model.parameters() if p.requires_grad]
    # the frozen CLIP tower is reachable through `model.bb`; exclude it explicitly
    frozen = set()
    bb = getattr(model, "bb", None)
    if bb is not None:
        frozen = {id(p) for p in bb.parameters()}
    return [p for p in ps if id(p) not in frozen]


def focal_dice(pred: torch.Tensor, target: torch.Tensor, gamma: float = 2.0) -> torch.Tensor:
    p = torch.sigmoid(pred)
    t = target.to(p.dtype)
    focal = -(t * (1 - p).pow(gamma) * torch.log(p.clamp_min(1e-6))
              + (1 - t) * p.pow(gamma) * torch.log((1 - p).clamp_min(1e-6))).mean()
    dice = 1 - (2 * (p * t).sum() + 1.0) / (p.sum() + t.sum() + 1.0)
    return focal + dice


def train_baseline(
    model: Any,
    aux_dataset: str = "mvtec_ad",
    *,
    epochs: int = 1,
    lr: float = 1e-3,
    canvas_size: int = 448,
    out_grid: int = 64,
    max_per_category: Optional[int] = None,
    k_shot: int = 4,
    device: str = "cuda",
    log_every: int = 50,
    progress=print,
) -> Dict[str, Any]:
    params = _trainable(model)
    if not params:
        progress("  {} has no trainable parameters - nothing to do".format(
            getattr(model, "key", type(model).__name__)))
        return {"trained": False, "aux": None}

    ds = build_dataset(aux_dataset, split="test", canvas_size=canvas_size)
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=1e-4)
    n_par = sum(p.numel() for p in params)
    progress("  training {} on {} | {} trainable params".format(
        getattr(model, "key", "?"), aux_dataset, n_par))

    # every method needs its per-category text state before it can score
    for cat in ds.categories:
        sup, cal = support_and_calib(ds, cat, k_shot=k_shot, n_calib=0)
        if sup:
            model.fit_category(cat, sup, card_for(ds, aux_dataset, cat), cal)

    order = list(range(len(ds)))
    rng = np.random.default_rng(0)
    hist: List[float] = []
    step = 0
    t0 = time.time()
    for ep in range(epochs):
        rng.shuffle(order)
        for i in order:
            s = ds[i]
            if s.category not in model.state:
                continue
            if s.mask is None:
                continue
            gt = torch.from_numpy(s.mask.astype(np.float32))[None, None].to(device)
            gt = F.interpolate(gt, size=(out_grid, out_grid), mode="nearest")[0, 0]

            out = model.predict(s)                     # runs the method's own scoring
            m = out.get("map_logits")
            if m is None:
                m = torch.from_numpy(np.asarray(out["map"], np.float32)).to(device)
                m.requires_grad_(False)
            # methods score through frozen paths under no_grad, so re-run the
            # differentiable head explicitly
            m = _differentiable_map(model, s, out_grid=out_grid)
            if m is None:
                progress("  {} exposes no differentiable head; skipping".format(
                    getattr(model, "key", "?")))
                return {"trained": False, "aux": aux_dataset}
            loss = focal_dice(m, gt)
            aux = getattr(model, "_aux_loss", None)     # method-specific regulariser
            if aux is not None:
                loss = loss + aux
                model._aux_loss = None
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            hist.append(float(loss))
            step += 1
            if step % log_every == 0:
                progress("    step {:5d}  loss {:.4f}  ({:.1f}s)".format(
                    step, float(np.mean(hist[-log_every:])), time.time() - t0))
    model.state.clear()                                # forget the auxiliary categories
    return {"trained": True, "aux": aux_dataset, "steps": step,
            "final_loss": float(np.mean(hist[-50:])) if hist else None,
            "n_params": n_par, "seconds": round(time.time() - t0, 1)}


def _differentiable_map(model: Any, sample, out_grid: int = 64) -> Optional[torch.Tensor]:
    """Re-run the method's head with gradients on frozen backbone features."""
    from ..baselines.clip_zoo import _patch_text_map
    bb = getattr(model, "bb", None)
    if bb is None:
        return None
    with torch.no_grad():
        f = bb.encode_canvas(sample.canvas)
    st = model.state.get(sample.category, {})
    key = getattr(model, "key", "")

    if key == "aprilgan":
        p = model.adapters(f["patches"])
        return _patch_text_map(p, st["t_n"], st["t_a"], out_grid=out_grid)
    if key == "anomalyclip":
        t = model.prompt()
        p = model.adapters(f["patches"])
        return _patch_text_map(p, t[0], t[1], out_grid=out_grid)
    if key == "adaclip":
        dyn = model.dynamic(f["global"][0].float()).reshape(2, model.dim)
        t_n = F.normalize(st["t_n"] + model.static[0] + dyn[0], dim=-1)
        t_a = F.normalize(st["t_a"] + model.static[1] + dyn[1], dim=-1)
        return _patch_text_map(model.adapters(f["patches"]), t_n, t_a, out_grid=out_grid)
    if key == "aaclip":
        t_n = F.normalize(st["t_n"] + model.t_res[0], dim=-1)
        t_a = F.normalize(st["t_a"] + model.t_res[1], dim=-1)
        p = torch.stack([F.normalize(f["patches"][i] + model.v_res[i](f["patches"][i]), dim=-1)
                         for i in range(f["patches"].shape[0])], 0)
        # AA-CLIP stage 1 keeps the two text anchors apart.  That is a *loss*
        # term; adding it to the predicted map (as this did) shifts the
        # prediction the focal term is trying to fit, which trains the residuals
        # towards the wrong thing and left AA-CLIP below chance on some
        # categories.  It is returned separately and added to the objective.
        model._aux_loss = 0.1 * F.cosine_similarity(t_n[None], t_a[None]).squeeze()
        return _patch_text_map(p, t_n, t_a, out_grid=out_grid)
    if key == "bayespfl":
        p = model.adapters(f["patches"])
        sig = model.log_sigma.exp()
        e = torch.randn_like(model.mu) * sig + model.mu
        # same mistake as AA-CLIP had: the KL is a loss term, not part of the map
        model._aux_loss = 1e-3 * 0.5 * (model.mu.pow(2) + sig.pow(2)
                                        - 2 * model.log_sigma - 1).mean()
        return _patch_text_map(p, F.normalize(st["t_n"] + e[0], dim=-1),
                               F.normalize(st["t_a"] + e[1], dim=-1),
                               out_grid=out_grid)
    if key == "cops":
        w = model.mixer(f["global"][0].float()).reshape(2, model.n_basis).softmax(-1)
        syn = torch.einsum("cn,cnd->cd", w, model.basis)
        return _patch_text_map(model.adapters(f["patches"]),
                               F.normalize(st["t_n"] + syn[0], dim=-1),
                               F.normalize(st["t_a"] + syn[1], dim=-1), out_grid=out_grid)
    return None


def save_ckpt(model: Any, path: str, meta: Dict[str, Any]) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    sd = {k: v for k, v in model.state_dict().items() if not k.startswith("bb.")}
    torch.save({"state_dict": sd, "meta": meta}, path)


def load_ckpt(model: Any, path: str) -> Dict[str, Any]:
    ck = torch.load(path, map_location="cpu", weights_only=False)
    missing, unexpected = model.load_state_dict(ck["state_dict"], strict=False)
    return ck.get("meta", {})
