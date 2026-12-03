"""Shared interface + prompt machinery for every baseline.

Every method in this package is run through the *same* dataset objects, the same
renderer, the same k-shot support sets and the same metric code as CANVAS.  That
is the only way a 10-method table means anything: differences in the numbers
then come from the methods, not from resolution, prompt ensembles, or a
different AUPRO implementation.

Each baseline declares what it needs, so the runner can report honestly:

  ``needs_training``  - has parameters that must be fitted on an auxiliary
                        labelled dataset (the APRIL-GAN / AnomalyCLIP protocol:
                        train on MVTec-AD, test on the other nine, and vice
                        versa so MVTec-AD itself is never trained on).
  ``needs_shots``     - needs k normal reference images at test time.
  ``needs_mllm``      - loads a multimodal LLM.
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from ..data.textbank import (ANOMALY_TEMPLATES, NORMAL_TEMPLATES,
                             compositional_prompts, simple_prompts)  # noqa: F401
from ..utils.project import project as _project

def upsample(x: torch.Tensor, g: int) -> torch.Tensor:
    """(G0, G0) -> (g, g) bilinear."""
    if x.shape[-1] == g:
        return x
    return F.interpolate(x[None, None], size=(g, g), mode="bilinear",
                         align_corners=False)[0, 0]


def gaussian_blur(x: torch.Tensor, sigma: float = 1.5) -> torch.Tensor:
    """Every method in this literature smooths its score map before scoring;
    doing it in one shared place keeps the comparison fair."""
    if sigma <= 0:
        return x
    r = max(int(3 * sigma), 1)
    k = torch.arange(-r, r + 1, device=x.device, dtype=x.dtype)
    k = torch.exp(-(k ** 2) / (2 * sigma ** 2))
    k = k / k.sum()
    y = x[None, None]
    y = F.conv2d(F.pad(y, (r, r, 0, 0), mode="reflect"), k.view(1, 1, 1, -1))
    y = F.conv2d(F.pad(y, (0, 0, r, r), mode="reflect"), k.view(1, 1, -1, 1))
    return y[0, 0]


def topk_score(m: torch.Tensor, frac: float = 0.01) -> float:
    # detach: the auxiliary-trained baselines keep requires_grad on their heads,
    # so scoring them at eval time would otherwise build an autograd graph per
    # image (and emit a warning on every call)
    f = m.detach().flatten()
    k = max(int(round(frac * f.numel())), 1)
    return float(torch.topk(f, k).values.mean())


class Baseline(nn.Module):
    """Common interface - deliberately identical to :class:`CANVAS`."""

    #: same canvas-map -> native-granularity projection CANVAS uses, so a video
    #: clip score becomes per-frame scores identically for every method
    project = staticmethod(_project)

    key: str = "baseline"
    paper: str = ""
    venue: str = ""
    year: int = 0
    needs_training: bool = False
    needs_shots: int = 0
    needs_mllm: bool = False

    def __init__(self, backbone, out_grid: int = 64, top_frac: float = 0.01,
                 blur: float = 1.5) -> None:
        super().__init__()
        self.bb = backbone
        self.out_grid = out_grid
        self.top_frac = top_frac
        self.blur = blur
        self.state: Dict[str, Any] = {}

    @torch.no_grad()
    def _encode(self, canvas: np.ndarray) -> Dict[str, torch.Tensor]:
        return self.bb.encode_canvas(canvas)

    def fit_category(self, category: str, support: Sequence[np.ndarray],
                     card: Dict[str, Any], calib: Sequence[np.ndarray] = ()) -> None:
        raise NotImplementedError

    def predict(self, sample) -> Dict[str, Any]:
        raise NotImplementedError

    # helper shared by every method that ends with a score map
    def _finish(self, m: torch.Tensor, sample,
                global_score: Optional[float] = None) -> Dict[str, Any]:
        """Blur, upsample, and turn the map into an image-level score.

        ``global_score`` is the method's *image-level* language score, i.e. the
        CLIP CLS token compared against the normal/anomalous text embeddings.
        Every CLIP-based detector in this family takes its classification
        decision from that term and uses the patch map for segmentation; scoring
        them from the patch map alone (as a naive harness would) drags WinCLIP
        on VisA from ~78 to ~63 AUROC and is simply not what the papers do. The
        two are combined with the same fixed 1:1 weight for every method.
        """
        m = gaussian_blur(upsample(m, self.out_grid), self.blur).detach()
        score = topk_score(m, self.top_frac)
        if global_score is not None:
            score = 0.5 * score + 0.5 * float(global_score)
        return {"map": m.detach().cpu().numpy(), "score": score,
                "uid": sample.uid, "label": int(sample.label),
                "category": sample.category}

    @staticmethod
    def global_text_score(global_emb: torch.Tensor, t_n: torch.Tensor,
                          t_a: torch.Tensor, temp: float = 0.07) -> float:
        """softmax over (normal, anomalous) of the CLS-token text similarity."""
        txt = torch.stack([F.normalize(t_n, dim=-1),
                           F.normalize(t_a, dim=-1)], 0).float().detach()
        g = F.normalize(global_emb.reshape(1, -1).float(), dim=-1).detach()
        return float(((g @ txt.t()) / temp).softmax(-1)[0, 1])
