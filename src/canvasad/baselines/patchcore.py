"""PatchCore (Roth et al., CVPR 2022) - the full-shot memory-bank reference.

Kept faithful to the paper, including the parts that are easy to drop and that
matter: WideResNet-50 ``layer2`` + ``layer3`` (not CLIP), 3x3 average pooling of
the feature map to widen the receptive field, greedy coreset subsampling at 1%,
and the re-weighted image score.  It is in the table because it is still the
strongest *full-shot* industrial detector, and any zero-/few-shot method that
does not say how far below it sits is hiding something.
"""
from __future__ import annotations

from typing import Any, Dict, Optional, Sequence

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from ..registry import BASELINES
from .common import Baseline, gaussian_blur, upsample


class _WRNFeatures(nn.Module):
    def __init__(self, device="cuda", size: int = 320):
        super().__init__()
        import timm
        self.net = timm.create_model("wide_resnet50_2", pretrained=True,
                                     features_only=True, out_indices=(1, 2)).to(device).eval()
        for p in self.net.parameters():
            p.requires_grad_(False)
        self.device = torch.device(device)
        self.size = size
        self.mean = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
        self.std = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)

    @torch.no_grad()
    def forward(self, canvas: np.ndarray) -> torch.Tensor:
        x = torch.from_numpy(np.ascontiguousarray(canvas[:1])).to(self.device)
        x = x.permute(0, 3, 1, 2).float().div_(255.0)
        x = F.interpolate(x, size=(self.size, self.size), mode="bilinear", align_corners=False)
        x = (x - self.mean) / self.std
        f2, f3 = self.net(x)
        # locally aware patch features: 3x3 average pooling, then f3 upsampled
        f2 = F.avg_pool2d(f2, 3, 1, 1)
        f3 = F.avg_pool2d(f3, 3, 1, 1)
        f3 = F.interpolate(f3, size=f2.shape[-2:], mode="bilinear", align_corners=False)
        f = torch.cat([f2, f3], 1)                       # (1, C, g, g)
        self.grid = f.shape[-1]
        return f.flatten(2).transpose(1, 2)[0]           # (P, C)


@BASELINES.register("patchcore")
class PatchCore(Baseline):
    key, paper, venue, year = "patchcore", "PatchCore", "CVPR", 2022
    needs_shots = -1                                     # -1 = use the whole normal pool

    def __init__(self, backbone=None, device: str = "cuda", coreset: float = 0.01,
                 n_neighbours: int = 9, size: int = 320, pre_cap: int = 200000,
                 max_bank: int = 12000, **kw) -> None:
        super().__init__(backbone, **kw)
        self.feat = _WRNFeatures(device=device, size=size)
        self.coreset = coreset
        self.n_neighbours = n_neighbours
        self.pre_cap = pre_cap
        self.max_bank = max_bank

    @torch.no_grad()
    def fit_category(self, category, support, card, calib=()):
        from ..models.npa import greedy_coreset
        grid = None
        # Bounded accumulation: KolektorSDD2's normal pool is 2087 images, and
        # holding every patch of it (2087 x 400 x 1536 floats) is ~5 GB before
        # the coreset even starts, which OOMs a shared GPU.  We keep a running
        # reservoir of at most `pre_cap` patches instead - the official
        # implementation likewise never runs exact k-center-greedy on the full
        # pool (it random-projects first).
        pool: Optional[torch.Tensor] = None
        seen = 0
        g = torch.Generator(device="cpu").manual_seed(0)
        for c in support:
            f = self.feat(c)
            grid = self.feat.grid
            seen += f.shape[0]
            pool = f if pool is None else torch.cat([pool, f], 0)
            if pool.shape[0] > 2 * self.pre_cap:
                keep = torch.randperm(pool.shape[0], generator=g)[:self.pre_cap]
                pool = pool[keep.to(pool.device)].contiguous()
        if pool is None:
            raise ValueError("PatchCore needs at least one normal image")
        if pool.shape[0] > self.pre_cap:
            keep = torch.randperm(pool.shape[0], generator=g)[:self.pre_cap]
            pool = pool[keep.to(pool.device)].contiguous()
        n = max(int(min(seen, self.pre_cap) * self.coreset), 64)
        n = min(n, self.max_bank, pool.shape[0])
        bank = pool[greedy_coreset(pool, n)]
        del pool
        torch.cuda.empty_cache()
        self.state[category] = {"bank": bank.contiguous(), "grid": grid}

    @torch.no_grad()
    def predict(self, sample):
        st = self.state[sample.category]
        q = self.feat(sample.canvas)
        d = torch.cdist(q, st["bank"])                   # (P, M)
        nn_d, nn_i = d.min(1)
        g = self.feat.grid
        m = gaussian_blur(upsample(nn_d.reshape(g, g), self.out_grid), self.blur)

        # PatchCore's re-weighted image score: if the maximally anomalous patch's
        # nearest bank entry is itself isolated, the anomaly is more credible.
        j = int(torch.argmax(nn_d))
        b_star = st["bank"][nn_i[j]]
        nb = torch.topk(torch.cdist(b_star[None], st["bank"])[0],
                        min(self.n_neighbours, st["bank"].shape[0]), largest=False).indices
        num = torch.exp(nn_d[j])
        den = torch.exp(torch.cdist(q[j][None], st["bank"][nb])[0]).sum()
        w = float(1.0 - num / den.clamp_min(1e-8))
        score = float(nn_d[j]) * max(w, 0.0) if den > 0 else float(nn_d[j])
        return {"map": m.cpu().numpy(), "score": score, "uid": sample.uid,
                "label": int(sample.label), "category": sample.category}
