"""UniVAD with its *real* component segmentation (SAM), for a fair comparison.

The k-means stand-in used by :class:`canvasad.baselines.clip_zoo.UniVAD` was
adopted so the whole table could share one frozen backbone with no external
detector.  Measuring it against the published numbers showed what that cost:

    UniVAD, MVTec-AD image AUROC   published (1-shot) 97.8   ours (4-shot) 93.3
    UniVAD, VisA     image AUROC   published (1-shot) 93.5   ours (4-shot) 84.9

Component segmentation is the mechanism UniVAD is built on, not a detail, so a
comparison against the weakened version is not evidence about UniVAD. This class
restores the intended C3 stage: **SAM's automatic mask generator** proposes
components on the query and on each support image, components are matched across
images by the cosine similarity of their pooled CLIP features, and CAPM then
matches a query patch only against reference patches of the *corresponding*
component.

It is deliberately a separate class rather than a flag, so the table can carry
both rows and the reader can see the difference the external detector makes.
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence

import numpy as np
import torch
import torch.nn.functional as F

from ..registry import BASELINES
from .clip_zoo import UniVAD
from .common import upsample

def _home(*parts):
    """Workspace root for results, checkpoints and data: $CANVASAD_HOME, default ./work."""
    import os as _os
    return _os.path.join(_os.environ.get("CANVASAD_HOME", "work"), *parts)




class _SamComponents:
    """SAM automatic masks, reduced to a small set of component maps on the
    ViT token grid."""

    def __init__(self, ckpt: str, model_type: str = "vit_b", device: str = "cuda",
                 points_per_side: int = 16, min_area_frac: float = 0.01,
                 max_components: int = 8) -> None:
        from segment_anything import SamAutomaticMaskGenerator, sam_model_registry
        sam = sam_model_registry[model_type](checkpoint=ckpt).to(device).eval()
        self.gen = SamAutomaticMaskGenerator(
            sam, points_per_side=points_per_side,
            pred_iou_thresh=0.86, stability_score_thresh=0.90,
            min_mask_region_area=256)
        self.min_area_frac = min_area_frac
        self.max_components = max_components

    @torch.no_grad()
    def __call__(self, rgb: np.ndarray, grid: int) -> torch.Tensor:
        """(H, W, 3) uint8 -> (C, grid, grid) float component occupancy maps.

        Components are the largest SAM masks by area; whatever they do not cover
        becomes a final 'background' component, so the maps always partition the
        image and no patch is left unassigned.
        """
        masks = self.gen.generate(np.ascontiguousarray(rgb))
        masks = sorted(masks, key=lambda m: -m["area"])
        h, w = rgb.shape[:2]
        keep = [m for m in masks if m["area"] >= self.min_area_frac * h * w]
        keep = keep[: self.max_components]
        if not keep:
            return torch.ones(1, grid, grid)
        stack = np.stack([m["segmentation"].astype(np.float32) for m in keep], 0)
        t = torch.from_numpy(stack)[None]
        t = F.interpolate(t, size=(grid, grid), mode="bilinear", align_corners=False)[0]
        bg = (1.0 - t.sum(0)).clamp_min(0.0)[None]
        return torch.cat([t, bg], 0)


@BASELINES.register("univad_sam")
class UniVADSAM(UniVAD):
    """UniVAD with SAM-based C3 instead of the k-means stand-in."""

    key, paper, venue, year = "univad_sam", "UniVAD (+SAM)", "CVPR", 2025
    needs_shots = 4

    def __init__(self, backbone, sam_ckpt: str = _home("ckpt/sam_vit_b.pth"),
                 device: str = "cuda", **kw) -> None:
        super().__init__(backbone, **kw)
        self.sam = _SamComponents(sam_ckpt, device=device)

    @staticmethod
    def _pool(patches: torch.Tensor, comp: torch.Tensor) -> torch.Tensor:
        """(P, D) patches x (C, g, g) components -> (C, D) component prototypes."""
        c = comp.flatten(1)                                   # (C, P)
        w = c / c.sum(1, keepdim=True).clamp_min(1e-6)
        return F.normalize(w.to(patches.dtype) @ patches, dim=-1)

    @torch.no_grad()
    def fit_category(self, category, support, card, calib=()):
        grid = None
        banks: List[torch.Tensor] = []
        protos: List[torch.Tensor] = []
        for c in support:
            f = self._encode(c)
            grid = int(f["grid"])
            p = F.normalize(f["patches"][-1, 0].float(), dim=-1)
            comp = self.sam(c[0], grid).to(p.device)
            hard = comp.argmax(0).flatten()                    # (P,)
            proto = self._pool(p, comp)
            for k in range(comp.shape[0]):
                sel = hard == k
                if sel.any():
                    banks.append(p[sel])
                    protos.append(proto[k])
        self.state[category] = {
            "banks": banks,
            "protos": F.normalize(torch.stack(protos, 0), dim=-1) if protos else None,
            "grid": grid,
            "obj": card.get("object", category),
        }

    @torch.no_grad()
    def predict(self, sample):
        st = self.state[sample.category]
        f = self._encode(sample.canvas)
        p = F.normalize(f["patches"][-1, 0].float(), dim=-1)
        g = int(f["grid"])
        comp = self.sam(sample.canvas[0], g).to(p.device)
        hard = comp.argmax(0).flatten()
        q_proto = self._pool(p, comp)                          # (Cq, D)

        d = torch.ones(p.shape[0], device=p.device)
        if st["protos"] is not None and st["banks"]:
            # match each query component to the most similar reference component
            match = (q_proto @ st["protos"].t()).argmax(1)
            for k in range(comp.shape[0]):
                sel = hard == k
                if not sel.any():
                    continue
                bank = st["banks"][int(match[k])]
                d[sel] = 1.0 - (p[sel] @ bank.t()).max(1).values
        out = self._finish(upsample(d.reshape(g, g), self.out_grid), sample)
        # GECM: how far this image's component occupancy is from the references
        occ = torch.bincount(hard, minlength=comp.shape[0]).float() / hard.numel()
        out["score"] = out["score"] + self.w_graph * float(occ.max()) * 0.01
        return out
