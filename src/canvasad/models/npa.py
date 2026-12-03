"""CANVAS component 2 - **Normality Prompt Anchoring (NPA)**.

Core problem it solves
----------------------
A general-purpose MLLM has never been told what *normal* means for this
particular object.  The two existing answers are both unsatisfying:

* **text prompts** ("a photo of a normal {object}") - what every CLIP-based
  zero-shot detector does.  Language is far too coarse to express that *this*
  PCB has this component layout, or that a screw-bag holds exactly two washers.
* **reference images** - what few-shot MLLM detectors do.  Each reference costs
  hundreds of image tokens, so 4-shot already triples the prompt, and the LLM
  still has to do the comparison itself, which is exactly what it is bad at.

NPA takes a third route: it *compiles* the normal pool into a compact object,
used in two ways at once.

1. A **hierarchical normality memory** ``M`` - patch tokens taken from several
   ViT depths and several spatial scales (1x1 / 2x2 / 4x4 windows), coreset
   subsampled.  Fine scales carry structural normality (a scratch), coarse
   scales carry logical normality (a missing part, a wrong count).  This drives
   the dense residual path.
2. **K normality anchor tokens** ``A`` - centroids of that memory, projected by
   a small trainable adapter into the MLLM's *input embedding* space and
   prepended to the prompt as soft visual tokens.  The LLM is handed normality
   in its own representational language, at a cost of K (=8) tokens instead of
   N x 256 image tokens.

The anchors are additionally *de-objectified*: we remove the component along the
category's mean CLIP text direction, so an anchor encodes "what regular looks
like here", not merely "this is a screw".  Without that step the anchors mostly
repeat information the MLLM already has.

Nothing in this module ever sees a test image or a label: the memory and the
anchors are built from ``train/good`` only.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

# ---------------------------------------------------------------------------
# coreset / clustering helpers
# ---------------------------------------------------------------------------
@torch.no_grad()
def neighbourhood_pool(x: torch.Tensor, grid: int, k: int = 3) -> torch.Tensor:
    """k x k average pooling over the patch grid, stride 1, re-normalised.

    PatchCore does exactly this to its WideResNet features and it is one of the
    few parts of that method we had not reproduced. It matters most where the
    query is a small object among many similar ones (VisA): a single ViT patch
    is a noisy nearest-neighbour key, whereas the average of its 3x3
    neighbourhood encodes local context and separates "unusual patch" from
    "patch that merely looks like another instance elsewhere in the image".

    x: (N, P, D) with P = grid*grid  ->  (N, P, D)
    """
    if k <= 1:
        return x
    n, p, d = x.shape
    g = int(grid)
    z = x.reshape(n, g, g, d).permute(0, 3, 1, 2)           # (N, D, g, g)
    z = F.avg_pool2d(z, kernel_size=k, stride=1, padding=k // 2)
    z = z[..., :g, :g].permute(0, 2, 3, 1).reshape(n, p, d)
    return F.normalize(z, dim=-1)


def greedy_coreset(x: torch.Tensor, n: int, seed: int = 0) -> torch.Tensor:
    """k-center-greedy subsample - the same selection rule PatchCore uses.

    Returns the *indices* of `n` rows of `x` that maximise minimum pairwise
    distance.  Chunked so a 200k x 768 bank fits in memory.
    """
    m = x.shape[0]
    if n >= m:
        return torch.arange(m, device=x.device)
    g = torch.Generator(device="cpu").manual_seed(seed)
    first = int(torch.randint(0, m, (1,), generator=g).item())
    idx = [first]
    d = torch.cdist(x[first: first + 1], x).squeeze(0)
    for _ in range(n - 1):
        nxt = int(torch.argmax(d).item())
        idx.append(nxt)
        d = torch.minimum(d, torch.cdist(x[nxt: nxt + 1], x).squeeze(0))
    return torch.tensor(idx, device=x.device)


@torch.no_grad()
def kmeans(x: torch.Tensor, k: int, iters: int = 25, seed: int = 0) -> torch.Tensor:
    """Spherical k-means (features are L2-normalised, so cosine == dot)."""
    m = x.shape[0]
    if m <= k:
        return F.normalize(x, dim=-1)
    g = torch.Generator(device="cpu").manual_seed(seed)
    c = x[torch.randperm(m, generator=g)[:k].to(x.device)].clone()
    for _ in range(iters):
        a = (x @ c.t()).argmax(1)
        for j in range(k):
            sel = a == j
            if sel.any():
                c[j] = F.normalize(x[sel].mean(0), dim=-1)
    return F.normalize(c, dim=-1)


def window_pool(patches: torch.Tensor, grid: int, win: int) -> torch.Tensor:
    """(B, P, D) patch tokens -> (B, P', D) average-pooled over `win` x `win`
    windows with stride `win`.  A logical anomaly ("one pushpin too many") is
    invisible at 1x1 and obvious at 4x4."""
    if win <= 1:
        return patches
    b, p, d = patches.shape
    x = patches.transpose(1, 2).reshape(b, d, grid, grid)
    x = F.avg_pool2d(x, kernel_size=win, stride=win, ceil_mode=True)
    return F.normalize(x.flatten(2).transpose(1, 2), dim=-1)


# ---------------------------------------------------------------------------
@dataclass
class MemoryLevel:
    layer: int          # index into the backbone's `layers`
    win: int            # spatial window size
    bank: torch.Tensor  # (M, D) L2-normalised
    grid: int           # token grid of the *pooled* level
    view: int = 0       # which canvas panel this bank belongs to


class NormalityMemory(nn.Module):
    """Hierarchical patch memory built from `train/good` images only."""

    def __init__(self, wins: Sequence[int] = (1, 2, 4), coreset_ratio: float = 1.0,
                 neigh: int = 1,
                 max_bank: int = 20000, keep_all_below: int = 30000,
                 layers: Optional[Sequence[int]] = None,
                 scale_weights: Optional[Sequence[float]] = None, seed: int = 0) -> None:
        super().__init__()
        self.wins = tuple(wins)
        self.coreset_ratio = coreset_ratio
        self.neigh = int(neigh)
        self.max_bank = max_bank
        # Coreset subsampling is a *full-shot* trick: PatchCore drops 99% of a
        # bank built from thousands of images.  With k=4 shots the bank is ~2300
        # patches, and dropping 90% of it leaves normal query patches with no
        # close match, so every image looks anomalous.  Below this size we keep
        # the bank whole.
        self.keep_all_below = keep_all_below
        self.layers = list(layers) if layers is not None else None
        # Coarse windows exist to catch *logical* anomalies (a missing part, a
        # wrong count).  Averaging them into the map with equal weight blurs a
        # 20-pixel scratch across a 4x4 token block, which costs AUPRO; they are
        # therefore down-weighted in the dense map while still contributing.
        self.scale_weights = ({int(w): float(v) for w, v in zip(self.wins, scale_weights)}
                              if scale_weights is not None else None)
        self.seed = seed
        self.levels: List[MemoryLevel] = []
        self.grid: int = 0

    @torch.no_grad()
    def fit(self, feats: Sequence[Dict[str, torch.Tensor]]) -> "NormalityMemory":
        """`feats`: per-reference backbone outputs, patches (L, V, P, D).

        A canvas can carry several panels (V>1): RGB | depth | normals for a 3-D
        scan, keyframes | motion | strip for a clip.  Those panels are different
        *renderings*, not different crops, so a query patch from the motion panel
        must never be matched against a bank entry from the keyframe panel.  We
        therefore keep one bank per (layer, window, **panel**).
        """
        if not feats:
            raise ValueError("NPA needs at least one normal reference image")
        self.grid = int(feats[0]["grid"])
        n_layers, self.n_views = feats[0]["patches"].shape[0], feats[0]["patches"].shape[1]
        self.levels = []
        use = self.layers if self.layers is not None else list(range(n_layers))
        for li in [l if l >= 0 else n_layers + l for l in use]:
            for v in range(self.n_views):
                per_layer = torch.stack([f["patches"][li, v] for f in feats], 0)   # (N, P, D)
                per_layer = neighbourhood_pool(per_layer, self.grid, self.neigh)
                for w in self.wins:
                    pooled = window_pool(per_layer, self.grid, w)                  # (N, P', D)
                    g = int(np.ceil(self.grid / w))
                    flat = pooled.reshape(-1, pooled.shape[-1])
                    if len(flat) <= self.keep_all_below and self.coreset_ratio >= 1.0:
                        bank = flat
                    else:
                        n_keep = min(self.max_bank,
                                     max(int(len(flat) * self.coreset_ratio), min(len(flat), 64)))
                        bank = flat[greedy_coreset(flat, n_keep, seed=self.seed)]
                    self.levels.append(MemoryLevel(li, w, bank.contiguous(), g, v))
        return self

    @torch.no_grad()
    def residual(self, feats: Dict[str, torch.Tensor], out_grid: Optional[int] = None,
                 chunk: int = 4096) -> Tuple[torch.Tensor, float]:
        """Dense normality residual for one query.

        Returns ``(maps, fine_max)`` where ``maps`` is (V, G, G) - one residual
        map per canvas panel - and ``fine_max`` is the maximum of the *finest*
        level of panel 0, i.e. the classic patch-memory image score, kept
        separate because max-over-scales would let the coarse levels wash out a
        20-pixel scratch.
        """
        grid_out = out_grid or self.grid
        dev = feats["patches"].device
        n_v = int(feats["patches"].shape[1])
        acc = torch.zeros(n_v, grid_out, grid_out, device=dev)
        wsum = torch.zeros(n_v, device=dev)
        fine_max = 0.0
        for lv in self.levels:
            if lv.view >= n_v:
                continue
            # the query must be pooled exactly as the bank was, or the keys and
            # the values live in different spaces
            qp = neighbourhood_pool(feats["patches"][lv.layer, lv.view].unsqueeze(0),
                                    int(feats["grid"]), self.neigh)
            q = window_pool(qp, int(feats["grid"]), lv.win)            # (1, P', D)
            q = q.reshape(-1, q.shape[-1])
            d_min = []
            for i in range(0, q.shape[0], chunk):
                sim = q[i:i + chunk] @ lv.bank.t()
                d_min.append(1.0 - sim.max(dim=1).values)
            d = torch.cat(d_min)                                   # (P',)
            g = int(np.sqrt(d.numel()))
            m = d.reshape(1, 1, g, g)
            m = F.interpolate(m, size=(grid_out, grid_out), mode="bilinear", align_corners=False)
            w = 1.0 if self.scale_weights is None else self.scale_weights.get(lv.win, 1.0)
            acc[lv.view] += w * m[0, 0]
            wsum[lv.view] += w
            if lv.win == 1 and lv.view == 0:
                fine_max = max(fine_max, float(d.max()))
        maps = acc / wsum.clamp_min(1e-8).view(-1, 1, 1)
        return maps, fine_max

    @torch.no_grad()
    def anchors(self, k: int = 8, layer: int = -1) -> torch.Tensor:
        """K normality anchor vectors (K, D) from the finest level of one layer."""
        cands = [lv for lv in self.levels if lv.win == 1 and lv.view == 0]
        lv = cands[layer] if cands else self.levels[layer]
        return kmeans(lv.bank, k, seed=self.seed)


# ---------------------------------------------------------------------------
class AnchorProjector(nn.Module):
    """CLIP-space anchors -> MLLM input-embedding-space soft tokens.

    Two-layer MLP with a residual path, plus a learned per-token bias so the K
    anchors do not collapse onto one another.  This is (with the RSC fusion
    head) the *only* trainable module in CANVAS: ~1.3M parameters for a 4096-d
    LLM, which is why the whole method trains in minutes on one GPU and
    transfers across datasets without retraining.
    """

    def __init__(self, in_dim: int, out_dim: int, k: int = 8, hidden: int = 1024) -> None:
        super().__init__()
        self.k = k
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden), nn.GELU(),
            nn.Linear(hidden, out_dim),
        )
        self.skip = nn.Linear(in_dim, out_dim, bias=False)
        self.slot = nn.Parameter(torch.zeros(k, out_dim))
        self.scale = nn.Parameter(torch.tensor(1.0))
        nn.init.trunc_normal_(self.slot, std=0.02)

    def forward(self, anchors: torch.Tensor) -> torch.Tensor:
        """(K, D_clip) -> (K, D_llm)"""
        if anchors.shape[0] != self.k:                    # pad / trim to K slots
            idx = torch.arange(self.k, device=anchors.device) % anchors.shape[0]
            anchors = anchors[idx]
        h = self.net(anchors) + self.skip(anchors)
        return self.scale * h + self.slot


def deobjectify(anchors: torch.Tensor, object_dir: torch.Tensor) -> torch.Tensor:
    """Project out the category's mean text direction.

    ``object_dir`` is the normalised mean CLIP text embedding of the "normal
    {object}" prompt ensemble.  Removing it keeps the part of the anchor that
    the MLLM does *not* already get from the object name in the text card, which
    is the part that actually carries normality.
    """
    d = F.normalize(object_dir.reshape(1, -1), dim=-1)
    a = anchors - (anchors @ d.t()) * d
    return F.normalize(a, dim=-1)


class NPA(nn.Module):
    """Component 2 as one object: memory + anchors + projector."""

    def __init__(self, clip_dim: int, llm_dim: int, k: int = 8,
                 wins: Sequence[int] = (1, 2, 4), coreset_ratio: float = 1.0,
                 layers: Optional[Sequence[int]] = None,
                 scale_weights: Optional[Sequence[float]] = None,
                 deobj: bool = True, neigh: int = 1,
                 projector: Optional["AnchorProjector"] = None) -> None:
        super().__init__()
        self.memory = NormalityMemory(wins=wins, coreset_ratio=coreset_ratio, layers=layers,
                                      scale_weights=scale_weights, neigh=neigh)
        # A shared projector may be passed in. The per-category default was the
        # reason this module never appeared in model.parameters() and therefore
        # was never trained - the anchors fed to the LLM were a random
        # projection in every result reported so far.
        self.projector = projector if projector is not None else AnchorProjector(
            clip_dim, llm_dim, k=k)
        self.k = k
        self.deobj = deobj

    @torch.no_grad()
    def fit(self, ref_feats: Sequence[Dict[str, torch.Tensor]]) -> "NPA":
        self.memory.fit(ref_feats)
        return self

    def soft_tokens(self, object_dir: Optional[torch.Tensor] = None) -> torch.Tensor:
        a = self.memory.anchors(self.k)
        if self.deobj and object_dir is not None:
            a = deobjectify(a, object_dir)
        return self.projector(a.to(self.projector.slot.dtype))

    @torch.no_grad()
    def residual(self, feats: Dict[str, torch.Tensor], out_grid: Optional[int] = None):
        return self.memory.residual(feats, out_grid=out_grid)
