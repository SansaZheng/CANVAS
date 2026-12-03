"""The one sample type every modality collapses into.

The whole point of CANVAS is that an industrial photo, an RGB+depth scan, a
surveillance clip and a multivariate sensor trace all arrive at the model as the
*same* object: a small stack of RGB "canvases" plus a text card plus whatever
raw tensor the expert branch still wants.  Everything downstream (encoder, MoE
router, MLLM reasoner, metrics) is written against this type only.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

# ---------------------------------------------------------------------------
# modality vocabulary
# ---------------------------------------------------------------------------
IMAGE = "image"          # single RGB photo            (MVTec-AD, VisA, Real-IAD, LOCO, medical)
RGB3D = "rgb3d"          # RGB + depth / point cloud   (MVTec 3D-AD)
VIDEO = "video"          # clip of frames              (Ped2, UCF-Crime)
TIMESERIES = "timeseries"  # multivariate signal       (UCR, SWaT)

MODALITIES: Sequence[str] = (IMAGE, RGB3D, VIDEO, TIMESERIES)
MODALITY_ID = {m: i for i, m in enumerate(MODALITIES)}

# granularity of the ground-truth localisation mask, per modality
GT_GRANULARITY = {
    IMAGE: "pixel",
    RGB3D: "pixel",     # MVTec 3D-AD ships 2D masks aligned to the RGB view
    VIDEO: "frame",
    TIMESERIES: "step",
}


@dataclass
class ADSample:
    """One evaluated unit: one image / one scan / one clip / one window."""

    uid: str
    modality: str
    dataset: str
    category: str

    #: (V, H, W, 3) uint8 — V rendered views.  V=1 for plain images.
    canvas: np.ndarray

    #: human/LLM-readable description of the object and of what "normal" means
    text: Dict[str, Any] = field(default_factory=dict)

    #: modality-specific raw payload kept for the expert branch
    #: image -> {}, rgb3d -> {"depth": HxW, "xyz": HxWx3}, video -> {"frames": TxHxWx3},
    #: timeseries -> {"values": TxC, "timestamps": T}
    raw: Dict[str, np.ndarray] = field(default_factory=dict)

    #: 0 = normal, 1 = anomalous
    label: int = 0

    #: localisation ground truth, or None when the split has none.
    #: pixel -> (H, W) uint8; frame -> (T,) uint8; step -> (T,) uint8
    mask: Optional[np.ndarray] = None

    #: few-shot support set: indices into the dataset's normal pool
    support: Optional[List[str]] = None

    meta: Dict[str, Any] = field(default_factory=dict)

    # -- convenience ------------------------------------------------------
    @property
    def n_views(self) -> int:
        return int(self.canvas.shape[0])

    @property
    def granularity(self) -> str:
        return GT_GRANULARITY[self.modality]

    def describe(self) -> str:
        """The text card handed to the MLLM alongside the canvas."""
        obj = self.text.get("object", self.category)
        parts = ["Object / signal: {}".format(obj)]
        if self.text.get("normal_desc"):
            parts.append("Normal appearance: {}".format(self.text["normal_desc"]))
        if self.text.get("anomaly_hints"):
            parts.append("Known defect types: {}".format(", ".join(self.text["anomaly_hints"])))
        if self.text.get("view_desc"):
            parts.append("Panels: {}".format(self.text["view_desc"]))
        if self.text.get("stats"):
            parts.append("Signal statistics: {}".format(self.text["stats"]))
        return "\n".join(parts)

    def validate(self) -> None:
        if self.modality not in MODALITY_ID:
            raise ValueError("unknown modality {!r}".format(self.modality))
        if self.canvas.ndim != 4 or self.canvas.shape[-1] != 3:
            raise ValueError(
                "canvas must be (V, H, W, 3), got {}".format(tuple(self.canvas.shape))
            )
        if self.canvas.dtype != np.uint8:
            raise ValueError("canvas must be uint8, got {}".format(self.canvas.dtype))
        if self.label not in (0, 1):
            raise ValueError("label must be 0/1, got {}".format(self.label))
        if self.mask is not None:
            g = self.granularity
            if g == "pixel" and self.mask.ndim != 2:
                raise ValueError("pixel mask must be 2-D, got {}".format(self.mask.ndim))
            if g in ("frame", "step") and self.mask.ndim != 1:
                raise ValueError("{} mask must be 1-D, got {}".format(g, self.mask.ndim))
            if self.mask.max(initial=0) > 1:
                raise ValueError("mask must be binary")
            # a sample labelled normal must not carry a positive mask
            if self.label == 0 and self.mask.max(initial=0) > 0:
                raise ValueError("normal sample {} has a non-empty mask".format(self.uid))


class ADDataset:
    """Minimal sequence protocol; `torch.utils.data.Dataset` is layered on in
    `canvasad.data.builder` so that this module stays torch-free."""

    name: str = "abstract"
    modality: str = IMAGE
    categories: Sequence[str] = ()

    def __len__(self) -> int:  # pragma: no cover - interface
        raise NotImplementedError

    def __getitem__(self, idx: int) -> ADSample:  # pragma: no cover - interface
        raise NotImplementedError

    # -- introspection used by the eval harness ---------------------------
    def summary(self) -> Dict[str, Any]:
        n_anom = sum(int(self[i].label) for i in range(len(self)))
        return {
            "name": self.name,
            "modality": self.modality,
            "n_samples": len(self),
            "n_anomalous": n_anom,
            "n_normal": len(self) - n_anom,
            "categories": list(self.categories),
            "granularity": GT_GRANULARITY[self.modality],
        }

    def __repr__(self) -> str:
        return "{}({})".format(type(self).__name__, json.dumps(self.summary(), ensure_ascii=False))
