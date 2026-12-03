"""Frozen vision/text towers shared by CANVAS and by every CLIP-based baseline.

Two things this module has to get right, because half of the zero-shot anomaly
detection literature lives or dies on them:

1. **Patch tokens in the joint space.**  CLIP's ``visual.proj`` is only ever
   applied to the CLS token.  Every CLIP-AD method (APRIL-GAN, AnomalyCLIP,
   AdaCLIP, AA-CLIP, Bayes-PFL) instead applies ``ln_post`` + ``proj`` to *all*
   patch tokens of several intermediate blocks, so that a patch can be compared
   against a text embedding.  We expose exactly that.

2. **Value-value attention.**  In the last blocks of a CLIP ViT, a patch token
   attends globally and stops describing its own location - which is why naive
   patch-text similarity produces blob-shaped, badly localised maps.  Replacing
   Q-K attention with V-V attention in the final block restores locality
   (Li et al., "CLIP Surgery"; used by WinCLIP+/SDP variants).  ``vv_attention``
   turns it on.

Everything here is frozen and run under ``torch.no_grad``; the only trainable
parameters in CANVAS live in :mod:`canvasad.models.npa` and
:mod:`canvasad.models.rsc`.
"""
from __future__ import annotations

import math
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

_OPENCLIP_ERR = None
try:
    import open_clip
except Exception as _e:                                   # pragma: no cover
    open_clip = None
    _OPENCLIP_ERR = _e


# ---------------------------------------------------------------------------
IMAGENET_MEAN = (0.48145466, 0.4578275, 0.40821073)      # CLIP's, not ImageNet's
IMAGENET_STD = (0.26862954, 0.26130258, 0.27577711)


def to_tensor(canvas: np.ndarray, size: int, device: torch.device) -> torch.Tensor:
    """(V, H, W, 3) uint8 -> (V, 3, size, size) normalised float on `device`."""
    x = torch.from_numpy(np.ascontiguousarray(canvas)).to(device)
    x = x.permute(0, 3, 1, 2).float().div_(255.0)
    if x.shape[-1] != size or x.shape[-2] != size:
        x = F.interpolate(x, size=(size, size), mode="bilinear", align_corners=False)
    mean = torch.tensor(IMAGENET_MEAN, device=device).view(1, 3, 1, 1)
    std = torch.tensor(IMAGENET_STD, device=device).view(1, 3, 1, 1)
    return (x - mean) / std


class CLIPBackbone(nn.Module):
    """open_clip ViT with per-layer patch tokens projected into the joint space."""

    def __init__(
        self,
        arch: str = "ViT-L-14-336-quickgelu",
        pretrained: str = "openai",
        layers: Sequence[int] = (6, 12, 18, 24),
        vv_attention: bool = True,
        device: str = "cuda",
        dtype: torch.dtype = torch.float32,
        cache_dir: Optional[str] = None,
    ) -> None:
        super().__init__()
        if open_clip is None:
            raise ImportError("open_clip_torch is required: {}".format(_OPENCLIP_ERR))
        self.device = torch.device(device)
        self.dtype = dtype
        model, _, preprocess = open_clip.create_model_and_transforms(
            arch, pretrained=pretrained, cache_dir=cache_dir
        )
        self.model = model.to(self.device).eval().to(dtype)
        for p in self.model.parameters():
            p.requires_grad_(False)
        self.tokenizer = open_clip.get_tokenizer(arch)
        self.preprocess = preprocess

        v = self.model.visual
        self.image_size = int(v.image_size[0] if isinstance(v.image_size, (tuple, list)) else v.image_size)
        self.patch_size = int(v.patch_embed.patch_size[0]) if hasattr(v, "patch_embed") \
            else int(v.conv1.kernel_size[0])
        self.grid = self.image_size // self.patch_size
        self.n_blocks = len(v.transformer.resblocks)
        self.layers = [l if l > 0 else self.n_blocks + l for l in layers]
        self.layers = sorted({min(max(l, 1), self.n_blocks) for l in self.layers})
        self.vv_attention = vv_attention
        self.embed_dim = int(self.model.text_projection.shape[1]) \
            if hasattr(self.model, "text_projection") and self.model.text_projection is not None \
            else int(v.output_dim)

    # -- text -------------------------------------------------------------
    @torch.no_grad()
    def encode_text(self, prompts: Sequence[str]) -> torch.Tensor:
        tok = self.tokenizer(list(prompts)).to(self.device)
        t = self.model.encode_text(tok).float()
        return F.normalize(t, dim=-1)

    # -- vision -----------------------------------------------------------
    def _embed(self, x: torch.Tensor) -> torch.Tensor:
        v = self.model.visual
        x = v.conv1(x.to(self.dtype))                       # (B, C, g, g)
        x = x.reshape(x.shape[0], x.shape[1], -1).permute(0, 2, 1)
        cls = v.class_embedding.to(x.dtype) + torch.zeros(
            x.shape[0], 1, x.shape[-1], dtype=x.dtype, device=x.device)
        x = torch.cat([cls, x], dim=1)
        x = x + v.positional_embedding.to(x.dtype)
        if getattr(v, "patch_dropout", None) is not None:
            x = v.patch_dropout(x)
        return v.ln_pre(x)

    @staticmethod
    def _vv_block(blk: nn.Module, x: torch.Tensor) -> torch.Tensor:
        """One residual block with Q-K-V attention replaced by V-V attention."""
        h = blk.ln_1(x)
        attn = blk.attn
        w, b = attn.in_proj_weight, attn.in_proj_bias
        d = h.shape[-1]
        vproj = F.linear(h, w[2 * d:], b[2 * d:] if b is not None else None)
        n_head = attn.num_heads
        B, N, _ = vproj.shape
        vh = vproj.reshape(B, N, n_head, d // n_head).transpose(1, 2)       # (B,H,N,dh)
        a = torch.softmax(vh @ vh.transpose(-1, -2) / math.sqrt(d // n_head), dim=-1)
        o = (a @ vh).transpose(1, 2).reshape(B, N, d)
        o = attn.out_proj(o)
        x = x + o
        return x + blk.mlp(blk.ln_2(x))

    @torch.no_grad()
    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        """`x`: (B, 3, S, S) normalised.  Returns global + per-layer patch tokens."""
        v = self.model.visual
        if x.shape[-1] != self.image_size:
            x = F.interpolate(x, size=(self.image_size,) * 2, mode="bilinear", align_corners=False)
        # open_clip >= 2.24 runs its blocks batch-first; older builds are
        # sequence-first.  Getting this backwards silently turns the ViT into
        # per-token self-attention over a length-1 sequence, which still returns
        # plausible-looking features and destroys every downstream number, so we
        # read the flag rather than assume.
        bf = bool(getattr(v.transformer, "batch_first", False))
        h = self._embed(x)                                   # (B, N, D)
        if not bf:
            h = h.permute(1, 0, 2)                           # (N, B, D)
        feats: List[torch.Tensor] = []
        h_std = None
        for i, blk in enumerate(v.transformer.resblocks, start=1):
            if self.vv_attention and i == self.n_blocks:
                # The last block is run twice: the standard path feeds the CLS
                # token (which is what CLIP aligned with text), the V-V path
                # feeds the patch tokens (which is what makes them local).
                h_std = blk(h)
                hb = h if bf else h.permute(1, 0, 2)
                hb = self._vv_block(blk, hb)
                h = hb if bf else hb.permute(1, 0, 2)
            else:
                h = blk(h)
            if i in self.layers:
                feats.append(h if bf else h.permute(1, 0, 2))   # (B, N, D)
        if h_std is None:
            h_std = h
        elif not bf:
            h_std = h_std.permute(1, 0, 2)

        out: Dict[str, torch.Tensor] = {}
        proj = v.proj
        patches = []
        for f in feats:
            f = v.ln_post(f)
            if proj is not None:
                f = f @ proj
            patches.append(F.normalize(f[:, 1:, :].float(), dim=-1))
        out["patches"] = torch.stack(patches, dim=0)        # (L, B, P, D)
        g = v.ln_post(h_std[:, 0, :])
        if proj is not None:
            g = g @ proj
        out["global"] = F.normalize(g.float(), dim=-1)      # (B, D)
        out["grid"] = torch.tensor(self.grid)
        return out

    @torch.no_grad()
    def encode_canvas(self, canvas: np.ndarray) -> Dict[str, torch.Tensor]:
        return self.forward(to_tensor(canvas, self.image_size, self.device))


class DINOv2Backbone(nn.Module):
    """Optional second tower.  DINOv2 patch features are stronger than CLIP's for
    pure nearest-neighbour matching (this is why PatchCore-style memory banks
    prefer self-supervised features), but they have no text space - so CANVAS
    uses DINOv2 for the residual path and CLIP for the semantic path when both
    are available."""

    def __init__(self, name: str = "vit_base_patch14_dinov2.lvd142m",
                 device: str = "cuda", img_size: int = 518,
                 layers: Sequence[int] = (-4, -1)) -> None:
        super().__init__()
        import timm
        self.device = torch.device(device)
        self.model = timm.create_model(name, pretrained=True, img_size=img_size,
                                       num_classes=0).to(self.device).eval()
        for p in self.model.parameters():
            p.requires_grad_(False)
        self.image_size = img_size
        self.patch_size = self.model.patch_embed.patch_size[0]
        self.grid = img_size // self.patch_size
        self.n_prefix = int(getattr(self.model, "num_prefix_tokens", 1))
        n = len(self.model.blocks)
        self.layers = sorted({(l if l >= 0 else n + l) for l in layers})
        self.embed_dim = self.model.embed_dim

    @torch.no_grad()
    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        if x.shape[-1] != self.image_size:
            x = F.interpolate(x, size=(self.image_size,) * 2, mode="bilinear", align_corners=False)
        h = self.model.patch_embed(x)
        h = self.model._pos_embed(h)
        h = self.model.norm_pre(h)
        feats = []
        for i, blk in enumerate(self.model.blocks):
            h = blk(h)
            if i in self.layers:
                feats.append(h[:, self.n_prefix:, :])
        patches = torch.stack([F.normalize(f.float(), dim=-1) for f in feats], 0)
        return {"patches": patches, "global": F.normalize(h[:, 0].float(), dim=-1),
                "grid": torch.tensor(self.grid)}

    @torch.no_grad()
    def encode_canvas(self, canvas: np.ndarray) -> Dict[str, torch.Tensor]:
        """Same entry point as CLIPBackbone, so a model can swap towers without
        knowing which one it got.  Deliberately no `encode_text`: DINOv2 has no
        text space, and CANVAS keys off that absence to disable its semantic
        stream rather than scoring against a meaningless vector."""
        return self.forward(to_tensor(canvas, self.image_size, self.device))
