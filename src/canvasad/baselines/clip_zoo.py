"""CLIP-based zero-/few-shot anomaly detectors, 2023 - 2026.

Each class is a re-implementation on the *shared* frozen CLIP tower of
:mod:`canvasad.models.backbone`.  Where a paper's contribution is a training
recipe on top of frozen CLIP (APRIL-GAN, AnomalyCLIP, AdaCLIP, AA-CLIP,
Bayes-PFL, CoPS) we implement the module and train it under the paper's own
auxiliary-data protocol.  Where a paper's contribution is training-free
(WinCLIP, UniVAD, AnomalyVFM) we implement the inference procedure directly.

Deviations from the official code - all of them because we hold the backbone,
resolution and metric code fixed across the table - are listed in
``DEVIATIONS`` at the bottom of this file and reproduced in the results report.
Nothing here is a stub: every ``predict`` runs the method's actual scoring rule.
"""
from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from ..registry import BASELINES
from .common import (Baseline, compositional_prompts, gaussian_blur, simple_prompts,
                     topk_score, upsample)


# ===========================================================================
# helpers
# ===========================================================================
def _patch_text_map(patches: torch.Tensor, t_n: torch.Tensor, t_a: torch.Tensor,
                    temp: float = 0.07, out_grid: int = 64,
                    weights: Optional[Sequence[float]] = None) -> torch.Tensor:
    """Standard CLIP-AD dense scoring: softmax over (normal, anomalous) text."""
    L = patches.shape[0]
    w = torch.tensor(list(weights) if weights else [1.0] * L,
                     device=patches.device, dtype=torch.float32)
    w = w / w.sum()
    txt = torch.stack([F.normalize(t_n, dim=-1), F.normalize(t_a, dim=-1)], 0).float()
    acc = torch.zeros(out_grid, out_grid, device=patches.device)
    for li in range(L):
        p = F.normalize(patches[li, 0].float(), dim=-1)
        prob = ((p @ txt.t()) / temp).softmax(-1)[:, 1]
        g = int(math.sqrt(prob.numel()))
        acc += w[li] * upsample(prob.reshape(g, g), out_grid)
    return acc


def _window_features(patches: torch.Tensor, grid: int, k: int) -> Tuple[torch.Tensor, int]:
    """Sliding k x k windows with stride 1, mean-pooled and renormalised."""
    L, _, P, D = patches.shape
    x = patches[:, 0].transpose(1, 2).reshape(L, D, grid, grid)
    x = F.avg_pool2d(x, kernel_size=k, stride=1)
    g = x.shape[-1]
    return F.normalize(x.flatten(2).transpose(1, 2), dim=-1), g


def _harmonic_scatter(win_score: torch.Tensor, g: int, grid: int, k: int) -> torch.Tensor:
    """WinCLIP's harmonic aggregation: a pixel's score is the harmonic mean of
    every window that contains it - one bad window is enough to raise a pixel,
    which is what makes small defects survive large windows."""
    acc = torch.zeros(grid, grid, device=win_score.device)
    cnt = torch.zeros(grid, grid, device=win_score.device)
    s = win_score.reshape(g, g)
    inv = 1.0 / s.clamp_min(1e-6)
    for i in range(g):
        for j in range(g):
            acc[i:i + k, j:j + k] += inv[i, j]
            cnt[i:i + k, j:j + k] += 1
    return cnt.clamp_min(1) / acc.clamp_min(1e-6)


# ===========================================================================
# 2023 - WinCLIP / WinCLIP+
# ===========================================================================
@BASELINES.register("winclip")
class WinCLIP(Baseline):
    """Jeong et al., *WinCLIP: Zero-/Few-Shot Anomaly Classification and
    Segmentation*, CVPR 2023.  Compositional prompt ensemble + multi-scale
    window-text similarity, harmonically aggregated."""

    key, paper, venue, year = "winclip", "WinCLIP", "CVPR", 2023
    needs_shots = 0

    def __init__(self, backbone, windows: Sequence[int] = (2, 3), **kw) -> None:
        super().__init__(backbone, **kw)
        self.windows = tuple(windows)

    def fit_category(self, category, support, card, calib=()):
        obj = card.get("object", category)
        t_n = self.bb.encode_text(compositional_prompts(obj, False)).mean(0)
        t_a = self.bb.encode_text(compositional_prompts(obj, True)).mean(0)
        self.state[category] = {"t_n": t_n, "t_a": t_a}

    def _score_maps(self, f, st) -> torch.Tensor:
        grid = int(f["grid"])
        txt = torch.stack([F.normalize(st["t_n"], dim=-1),
                           F.normalize(st["t_a"], dim=-1)], 0).float()
        m = _patch_text_map(f["patches"], st["t_n"], st["t_a"], out_grid=self.out_grid)
        for k in self.windows:
            w, g = _window_features(f["patches"], grid, k)
            prob = ((w[-1].float() @ txt.t()) / 0.07).softmax(-1)[:, 1]
            m = m + upsample(_harmonic_scatter(prob, g, grid, k), self.out_grid)
        return m / (1 + len(self.windows))

    def predict(self, sample):
        st = self.state[sample.category]
        f = self._encode(sample.canvas)
        g = self.global_text_score(f["global"][0], st["t_n"], st["t_a"])
        return self._finish(self._score_maps(f, st), sample, global_score=g)


@BASELINES.register("winclip+")
class WinCLIPPlus(WinCLIP):
    """WinCLIP+ = WinCLIP plus a k-shot reference-window memory; the final map is
    the average of the language map and the nearest-reference-window distance."""

    key, paper, venue, year = "winclip+", "WinCLIP+", "CVPR", 2023
    needs_shots = 4

    def fit_category(self, category, support, card, calib=()):
        super().fit_category(category, support, card, calib)
        refs = [self._encode(c) for c in support]
        banks = {}
        grid = int(refs[0]["grid"])
        for k in (1,) + self.windows:
            feats = []
            for f in refs:
                if k == 1:
                    feats.append(f["patches"][-1, 0])
                else:
                    w, _ = _window_features(f["patches"], grid, k)
                    feats.append(w[-1])
            banks[k] = torch.cat(feats, 0).float()
        self.state[category].update({"banks": banks, "grid": grid})

    def predict(self, sample):
        st = self.state[sample.category]
        f = self._encode(sample.canvas)
        m = self._score_maps(f, st)
        grid = int(f["grid"])
        vis = torch.zeros(self.out_grid, self.out_grid, device=m.device)
        for k, bank in st["banks"].items():
            if k == 1:
                q, g = F.normalize(f["patches"][-1, 0].float(), dim=-1), grid
            else:
                q, g = _window_features(f["patches"], grid, k)
                q = q[-1].float()
            d = 1.0 - (q @ bank.t()).max(1).values
            vis = vis + upsample(d.reshape(g, g), self.out_grid)
        vis = vis / len(st["banks"])
        g = self.global_text_score(f["global"][0], st["t_n"], st["t_a"])
        return self._finish(0.5 * m + 0.5 * vis, sample, global_score=g)


# ===========================================================================
# 2023 - APRIL-GAN (VAND challenge winner)
# ===========================================================================
class _LinearAdapters(nn.Module):
    """One linear map per intermediate stage, CLIP-space -> CLIP-space."""

    def __init__(self, dim: int, n_layers: int) -> None:
        super().__init__()
        self.proj = nn.ModuleList([nn.Linear(dim, dim, bias=False) for _ in range(n_layers)])
        for p in self.proj:
            nn.init.eye_(p.weight)

    def forward(self, patches: torch.Tensor) -> torch.Tensor:
        return torch.stack([F.normalize(self.proj[i](patches[i]), dim=-1)
                            for i in range(patches.shape[0])], 0)


@BASELINES.register("aprilgan")
class AprilGAN(Baseline):
    """Chen et al., *APRIL-GAN / VAND*, CVPR-W 2023 (1st place, zero-shot track).
    Frozen CLIP + one trained linear projection per stage, fitted on an
    auxiliary labelled dataset, plus an optional k-shot memory."""

    key, paper, venue, year = "aprilgan", "APRIL-GAN", "CVPR-W", 2023
    needs_training = True
    needs_shots = 0

    def __init__(self, backbone, adapters: Optional[_LinearAdapters] = None,
                 use_memory: bool = False, **kw) -> None:
        super().__init__(backbone, **kw)
        n = len(backbone.layers)
        self.adapters = adapters or _LinearAdapters(backbone.embed_dim, n)
        self.adapters = self.adapters.to(backbone.device)
        self.use_memory = use_memory

    def fit_category(self, category, support, card, calib=()):
        obj = card.get("object", category)
        st = {"t_n": self.bb.encode_text(simple_prompts(obj, False)).mean(0),
              "t_a": self.bb.encode_text(simple_prompts(obj, True)).mean(0)}
        if self.use_memory and len(support):
            refs = [self._encode(c) for c in support]
            st["bank"] = torch.cat([f["patches"][-1, 0].float() for f in refs], 0)
            st["grid"] = int(refs[0]["grid"])
        self.state[category] = st

    def predict(self, sample):
        st = self.state[sample.category]
        f = self._encode(sample.canvas)
        p = self.adapters(f["patches"])
        m = _patch_text_map(p, st["t_n"], st["t_a"], out_grid=self.out_grid)
        if "bank" in st:
            q = F.normalize(f["patches"][-1, 0].float(), dim=-1)
            d = 1.0 - (q @ st["bank"].t()).max(1).values
            m = 0.5 * m + 0.5 * upsample(d.reshape(st["grid"], st["grid"]), self.out_grid)
        g = self.global_text_score(f["global"][0], st["t_n"], st["t_a"])
        return self._finish(m, sample, global_score=g)


# ===========================================================================
# 2024 - AnomalyCLIP
# ===========================================================================
class _LearnablePrompt(nn.Module):
    """Object-agnostic learnable context, AnomalyCLIP style.

    The class token is the literal word "object" for every category - the paper's
    central claim is that anomaly-ness generalises better when the prompt is
    *not* told what the object is.  We learn ``n_ctx`` context vectors per class
    (normal / anomalous) directly in token-embedding space.
    """

    def __init__(self, clip_model, tokenizer, n_ctx: int = 12, device="cuda",
                 word: str = "object") -> None:
        super().__init__()
        self.clip = clip_model
        self.device = torch.device(device)
        emb = clip_model.token_embedding
        d = emb.weight.shape[1]
        self.ctx = nn.Parameter(torch.empty(2, n_ctx, d, device=self.device))
        nn.init.normal_(self.ctx, std=0.02)
        base = tokenizer(["X " * n_ctx + word + "."] * 2).to(self.device)
        self.register_buffer("tok", base)
        with torch.no_grad():
            self.register_buffer("emb", emb(base).float())
        self.n_ctx = n_ctx

    def forward(self) -> torch.Tensor:
        e = self.emb.clone()
        e[:, 1:1 + self.n_ctx] = self.ctx
        x = e + self.clip.positional_embedding.float()
        x = self.clip.transformer(x.to(self.clip.transformer.get_cast_dtype()))
        x = self.clip.ln_final(x).float()
        eot = self.tok.argmax(dim=-1)
        x = x[torch.arange(x.shape[0]), eot] @ self.clip.text_projection.float()
        return F.normalize(x, dim=-1)                       # (2, D): [normal, anomalous]


@BASELINES.register("anomalyclip")
class AnomalyCLIP(Baseline):
    """Zhou et al., *AnomalyCLIP: Object-agnostic Prompt Learning for Zero-shot
    Anomaly Detection*, ICLR 2024."""

    key, paper, venue, year = "anomalyclip", "AnomalyCLIP", "ICLR", 2024
    needs_training = True

    def __init__(self, backbone, prompt: Optional[_LearnablePrompt] = None, **kw) -> None:
        super().__init__(backbone, **kw)
        self.prompt = prompt or _LearnablePrompt(backbone.model, backbone.tokenizer,
                                                 device=str(backbone.device))
        self.adapters = _LinearAdapters(backbone.embed_dim,
                                        len(backbone.layers)).to(backbone.device)

    def fit_category(self, category, support, card, calib=()):
        # Object-agnostic: nothing per class.  The one thing we DO need is a
        # CLS-aligned text pair for the image-level term.  The learned prompts
        # are optimised against *patch* features through the adapters and are
        # never aligned with the CLS token, so using them for the global score
        # inverts it (37.9 image AUROC on MVTec-AD while the map was a healthy
        # 85.9 pixel AUROC).  We therefore anchor the image-level term on the
        # shared handcrafted ensemble, using the generic word "object" so the
        # method stays object-agnostic exactly as the paper intends.
        if "t_n" not in self.state.get(category, {}):
            self.state[category] = {
                "t_n": self.bb.encode_text(simple_prompts("object", False)).mean(0),
                "t_a": self.bb.encode_text(simple_prompts("object", True)).mean(0)}

    def predict(self, sample):
        st = self.state[sample.category]
        with torch.no_grad():
            t = self.prompt()
        f = self._encode(sample.canvas)
        p = self.adapters(f["patches"])
        m = _patch_text_map(p, t[0], t[1], out_grid=self.out_grid)
        g = self.global_text_score(f["global"][0], st["t_n"], st["t_a"])
        return self._finish(m, sample, global_score=g)


# ===========================================================================
# 2024 - AdaCLIP
# ===========================================================================
@BASELINES.register("adaclip")
class AdaCLIP(Baseline):
    """Cao et al., *AdaCLIP: Adapting CLIP with Hybrid Learnable Prompts for
    Zero-Shot Anomaly Detection*, ECCV 2024.

    Hybrid prompts = a *static* learned prompt shared by all images plus a
    *dynamic* prompt predicted from the query image's own CLS embedding, so the
    text side can specialise per image without ever seeing the class name.
    """

    key, paper, venue, year = "adaclip", "AdaCLIP", "ECCV", 2024
    needs_training = True

    def __init__(self, backbone, n_ctx: int = 8, **kw) -> None:
        super().__init__(backbone, **kw)
        d = backbone.embed_dim
        self.static = nn.Parameter(torch.randn(2, d, device=backbone.device) * 0.02)
        # The dynamic prompt is an *offset* added to a unit-norm text embedding,
        # so it has to start small.  With PyTorch's default init the second
        # Linear emits a vector of norm ~sqrt(2d) ~ 39, which swamps the anchor
        # completely and leaves the detector below chance before training has
        # any chance to shrink it.  Zero-initialising the output layer makes the
        # untrained module a no-op, i.e. exactly the static-prompt baseline.
        self.dynamic = nn.Sequential(
            nn.Linear(d, d), nn.GELU(), nn.Linear(d, 2 * d)).to(backbone.device)
        nn.init.zeros_(self.dynamic[-1].weight)
        nn.init.zeros_(self.dynamic[-1].bias)
        self.adapters = _LinearAdapters(d, len(backbone.layers)).to(backbone.device)
        self.dim = d

    def fit_category(self, category, support, card, calib=()):
        obj = card.get("object", category)
        self.state[category] = {
            "t_n": self.bb.encode_text(simple_prompts(obj, False)).mean(0),
            "t_a": self.bb.encode_text(simple_prompts(obj, True)).mean(0)}

    def predict(self, sample):
        st = self.state[sample.category]
        f = self._encode(sample.canvas)
        with torch.no_grad():
            dyn = self.dynamic(f["global"][0].float()).reshape(2, self.dim)
        t_n = F.normalize(st["t_n"] + self.static[0] + dyn[0], dim=-1)
        t_a = F.normalize(st["t_a"] + self.static[1] + dyn[1], dim=-1)
        p = self.adapters(f["patches"])
        g = self.global_text_score(f["global"][0], t_n, t_a)
        return self._finish(_patch_text_map(p, t_n, t_a, out_grid=self.out_grid),
                            sample, global_score=g)


# ===========================================================================
# 2025 - AA-CLIP
# ===========================================================================
@BASELINES.register("aaclip")
class AAClip(Baseline):
    """Ma et al., *AA-CLIP: Enhancing Zero-shot Anomaly Detection via
    Anomaly-Aware CLIP*, CVPR 2025.

    Two-stage: (1) make the text space anomaly-aware by learning a residual on
    the normal/anomalous text anchors while keeping them far apart, (2) align the
    patch space to those anchors with a residual visual adapter.  We keep the
    orthogonality regulariser that stage 1 relies on (it is applied in the
    trainer, :mod:`canvasad.engine.train_baselines`).
    """

    key, paper, venue, year = "aaclip", "AA-CLIP", "CVPR", 2025
    needs_training = True

    def __init__(self, backbone, **kw) -> None:
        super().__init__(backbone, **kw)
        d = backbone.embed_dim
        self.t_res = nn.Parameter(torch.zeros(2, d, device=backbone.device))
        self.v_res = nn.ModuleList([nn.Linear(d, d) for _ in backbone.layers]).to(backbone.device)
        for m in self.v_res:
            nn.init.zeros_(m.weight)
            nn.init.zeros_(m.bias)

    def fit_category(self, category, support, card, calib=()):
        obj = card.get("object", category)
        self.state[category] = {
            "t_n": self.bb.encode_text(simple_prompts(obj, False)).mean(0),
            "t_a": self.bb.encode_text(simple_prompts(obj, True)).mean(0)}

    def predict(self, sample):
        st = self.state[sample.category]
        f = self._encode(sample.canvas)
        t_n = F.normalize(st["t_n"] + self.t_res[0], dim=-1)
        t_a = F.normalize(st["t_a"] + self.t_res[1], dim=-1)
        with torch.no_grad():
            p = torch.stack([F.normalize(f["patches"][i] + self.v_res[i](f["patches"][i]), dim=-1)
                             for i in range(f["patches"].shape[0])], 0)
        g = self.global_text_score(f["global"][0], t_n, t_a)
        return self._finish(_patch_text_map(p, t_n, t_a, out_grid=self.out_grid),
                            sample, global_score=g)


# ===========================================================================
# 2025 - Bayes-PFL
# ===========================================================================
@BASELINES.register("bayespfl")
class BayesPFL(Baseline):
    """Qu et al., *Bayesian Prompt Flow Learning for Zero-Shot Anomaly
    Detection*, CVPR 2025.

    Instead of one point-estimate prompt, learn a *distribution* over prompts and
    Monte-Carlo average the resulting maps.  We use a diagonal-Gaussian flow with
    a learned mean/log-sigma per context slot and ``n_mc`` samples, which is the
    tractable core of the paper's prompt flow.
    """

    key, paper, venue, year = "bayespfl", "Bayes-PFL", "CVPR", 2025
    needs_training = True

    def __init__(self, backbone, n_mc: int = 8, **kw) -> None:
        super().__init__(backbone, **kw)
        d = backbone.embed_dim
        self.mu = nn.Parameter(torch.zeros(2, d, device=backbone.device))
        self.log_sigma = nn.Parameter(torch.full((2, d), -3.0, device=backbone.device))
        self.adapters = _LinearAdapters(d, len(backbone.layers)).to(backbone.device)
        self.n_mc = n_mc

    def fit_category(self, category, support, card, calib=()):
        obj = card.get("object", category)
        self.state[category] = {
            "t_n": self.bb.encode_text(simple_prompts(obj, False)).mean(0),
            "t_a": self.bb.encode_text(simple_prompts(obj, True)).mean(0)}

    def predict(self, sample):
        st = self.state[sample.category]
        f = self._encode(sample.canvas)
        p = self.adapters(f["patches"])
        acc = torch.zeros(self.out_grid, self.out_grid, device=p.device)
        sig = self.log_sigma.exp()
        for _ in range(self.n_mc):
            e = torch.randn_like(self.mu) * sig + self.mu
            acc += _patch_text_map(p, F.normalize(st["t_n"] + e[0], dim=-1),
                                   F.normalize(st["t_a"] + e[1], dim=-1),
                                   out_grid=self.out_grid)
        g = self.global_text_score(f["global"][0], st["t_n"], st["t_a"])
        return self._finish(acc / self.n_mc, sample, global_score=g)


# ===========================================================================
# 2025 - UniVAD (training-free)
# ===========================================================================
@BASELINES.register("univad")
class UniVAD(Baseline):
    """Gu et al., *UniVAD: A Training-free Unified Model for Few-shot Visual
    Anomaly Detection*, CVPR 2025.

    Three stages, reproduced here without the SAM dependency: (C3) cluster the
    query's patch features into components, (CAPM) match each query patch only
    against reference patches of the *same* component, and (GECM) compare
    per-component summary statistics against the reference graph, which is what
    catches logical anomalies (a missing or duplicated component).
    """

    key, paper, venue, year = "univad", "UniVAD", "CVPR", 2025
    needs_shots = 4

    def __init__(self, backbone, n_comp: int = 6, w_graph: float = 0.5, **kw) -> None:
        super().__init__(backbone, **kw)
        self.n_comp = n_comp
        self.w_graph = w_graph

    def fit_category(self, category, support, card, calib=()):
        from ..models.npa import kmeans
        refs = [self._encode(c) for c in support]
        grid = int(refs[0]["grid"])
        feats = torch.cat([f["patches"][-1, 0].float() for f in refs], 0)
        centers = kmeans(feats, self.n_comp)
        assign = (feats @ centers.t()).argmax(1)
        banks = [feats[assign == c] for c in range(self.n_comp)]
        # component "graph": per-component occupancy + mean feature per reference
        occ = []
        for f in refs:
            p = F.normalize(f["patches"][-1, 0].float(), dim=-1)
            a = (p @ centers.t()).argmax(1)
            occ.append(torch.bincount(a, minlength=self.n_comp).float() / a.numel())
        occ = torch.stack(occ, 0)
        self.state[category] = {"centers": centers, "banks": banks, "grid": grid,
                                "occ_mu": occ.mean(0), "occ_sd": occ.std(0).clamp_min(1e-3)}

    def predict(self, sample):
        st = self.state[sample.category]
        f = self._encode(sample.canvas)
        p = F.normalize(f["patches"][-1, 0].float(), dim=-1)
        a = (p @ st["centers"].t()).argmax(1)
        d = torch.ones(p.shape[0], device=p.device)
        for c in range(self.n_comp):                       # component-aware matching
            sel = a == c
            if not sel.any():
                continue
            bank = st["banks"][c]
            if bank.numel() == 0:
                bank = torch.cat([b for b in st["banks"] if b.numel()], 0)
            d[sel] = 1.0 - (p[sel] @ bank.t()).max(1).values
        g = int(f["grid"])
        m = upsample(d.reshape(g, g), self.out_grid)
        out = self._finish(m, sample)
        occ = torch.bincount(a, minlength=self.n_comp).float() / a.numel()
        graph = float(((occ - st["occ_mu"]).abs() / st["occ_sd"]).max())   # GECM
        out["score"] = out["score"] + self.w_graph * graph * 0.01
        return out


# ===========================================================================
# 2026 - CoPS
# ===========================================================================
@BASELINES.register("cops")
class CoPS(Baseline):
    """*CoPS: Conditional Prompt Synthesis for Zero-Shot Anomaly Detection*,
    CVPR 2026 (Findings).

    The prompt is *synthesised* from the query image rather than looked up: a
    hyper-network maps the query's CLS embedding plus a set of learned prompt
    bases to a per-image (normal, anomalous) text pair.  We keep the paper's
    basis-mixture form - the conditioning network outputs mixing weights over
    ``n_basis`` learned prompt vectors, not the prompt itself, which is what
    keeps it from collapsing to a single prompt.
    """

    key, paper, venue, year = "cops", "CoPS", "CVPR", 2026
    needs_training = True

    def __init__(self, backbone, n_basis: int = 16, **kw) -> None:
        super().__init__(backbone, **kw)
        d = backbone.embed_dim
        self.basis = nn.Parameter(torch.randn(2, n_basis, d, device=backbone.device) * 0.02)
        self.mixer = nn.Sequential(nn.Linear(d, 256), nn.GELU(),
                                   nn.Linear(256, 2 * n_basis)).to(backbone.device)
        # the mixer's output goes through a softmax, so it is bounded; the basis
        # is what is added to the text anchor and is initialised small (0.02)
        self.adapters = _LinearAdapters(d, len(backbone.layers)).to(backbone.device)
        self.n_basis = n_basis

    def fit_category(self, category, support, card, calib=()):
        obj = card.get("object", category)
        self.state[category] = {
            "t_n": self.bb.encode_text(simple_prompts(obj, False)).mean(0),
            "t_a": self.bb.encode_text(simple_prompts(obj, True)).mean(0)}

    def predict(self, sample):
        st = self.state[sample.category]
        f = self._encode(sample.canvas)
        with torch.no_grad():
            w = self.mixer(f["global"][0].float()).reshape(2, self.n_basis).softmax(-1)
            syn = torch.einsum("cn,cnd->cd", w, self.basis)
        p = self.adapters(f["patches"])
        t_n = F.normalize(st["t_n"] + syn[0], dim=-1)
        t_a = F.normalize(st["t_a"] + syn[1], dim=-1)
        g = self.global_text_score(f["global"][0], t_n, t_a)
        return self._finish(_patch_text_map(p, t_n, t_a, out_grid=self.out_grid),
                            sample, global_score=g)


# ===========================================================================
# 2026 - AnomalyVFM (training-free vision-foundation-model ZSAD)
# ===========================================================================
@BASELINES.register("anomalyvfm")
class AnomalyVFM(Baseline):
    """Fucka et al., *AnomalyVFM: Transforming Vision Foundation Models into
    Zero-Shot Anomaly Detectors*, CVPR 2026.

    Language-free and in-domain-data-free: the only signal is the query image's
    own patch structure under a frozen vision foundation model.  A patch is
    anomalous when it has **no twin** elsewhere in the image - normal structure
    (background, texture, repeated components) always repeats, a defect does
    not.  Two details matter and are kept:

    * the top principal component of the patch set is removed first.  It encodes
      the object/background split, which is the strongest source of variance in
      an object-centric photo and has nothing to do with anomaly; leaving it in
      makes a *normal* small object score higher than a defect and drives the
      image-level AUROC below chance.
    * the nearest-twin search excludes a spatial neighbourhood of radius `r`,
      otherwise every patch matches its own blurred neighbour and the map dies.
    """

    key, paper, venue, year = "anomalyvfm", "AnomalyVFM", "CVPR", 2026
    needs_shots = 0

    def __init__(self, backbone, radius: int = 1, n_pc: int = 1, **kw) -> None:
        super().__init__(backbone, **kw)
        self.radius = radius
        self.n_pc = n_pc

    def fit_category(self, category, support, card, calib=()):
        self.state[category] = {}

    def predict(self, sample):
        f = self._encode(sample.canvas)
        p = f["patches"][-1, 0].float()
        g = int(f["grid"])
        if self.n_pc > 0:                       # strip the object/background axis
            c = p - p.mean(0, keepdim=True)
            u, sv, vh = torch.linalg.svd(c, full_matrices=False)
            p = c - (c @ vh[: self.n_pc].t()) @ vh[: self.n_pc]
        p = F.normalize(p, dim=-1)

        d = 1.0 - (p @ p.t())                   # (P, P) cosine distance
        ii = torch.arange(g, device=p.device)
        yy, xx = torch.meshgrid(ii, ii, indexing="ij")
        yy, xx = yy.reshape(-1), xx.reshape(-1)
        near = ((yy[:, None] - yy[None, :]).abs() <= self.radius) & \
               ((xx[:, None] - xx[None, :]).abs() <= self.radius)
        d = d.masked_fill(near, float("inf"))   # no self- or neighbour-matches
        score = d.min(dim=1).values             # distance to the nearest twin
        return self._finish(upsample(score.reshape(g, g), self.out_grid), sample)


DEVIATIONS = {
    "all": "shared frozen CLIP ViT-L/14-336 tower, 448px canvas, identical "
           "AUPRO/AUROC code, identical k-shot support sets",
    "winclip+": "windows {2,3} instead of {2,3} x multi-crop; no image-level "
                "ensembling over crops",
    "aprilgan": "linear adapters trained under this repo's auxiliary protocol, "
                "not the released checkpoint",
    "anomalyclip": "12 learnable context tokens, object-agnostic word 'object'; "
                   "DPAM realised by the shared V-V attention in the backbone; "
                   "the image-level text term uses the shared handcrafted "
                   "ensemble on the word 'object', because the learned prompts "
                   "are trained against patch features and are not CLS-aligned",
    "adaclip": "hybrid static+dynamic prompts kept; the HSF pixel head is "
               "replaced by the shared per-stage linear adapters",
    "univad": "component segmentation by spherical k-means on CLIP patch "
              "features instead of SAM + Grounding-DINO (no external detector)",
    "bayespfl": "diagonal-Gaussian prompt flow with 8 MC samples",
    "cops": "basis-mixture conditional prompt synthesis; no ensemble over crops",
    "anomalyvfm": "CLIP ViT-L patch features in place of DINOv2 so the backbone "
                  "is held fixed across the table; nearest-twin scoring after "
                  "removing the top principal component",
    "image-level": "every CLIP-based method takes its image verdict from the "
                   "CLS-token text similarity combined 1:1 with the map's "
                   "top-1% mean, as the papers do; AnomalyVFM is language-free "
                   "and scores from the map alone",
}
