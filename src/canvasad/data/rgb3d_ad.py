"""MVTec 3D-AD — the one genuinely *multi-modal* benchmark in the suite.

Layout::

    <root>/<category>/train/good/{rgb,xyz}/*.{png,tiff}
                     /test/<defect>/{rgb,xyz,gt}/*.png

`xyz` is a 3-channel float TIFF of camera-space coordinates; invalid pixels are
exactly (0, 0, 0).  We take z as depth, zero-fill the invalid region, and hand
both the RGB frame and the depth map to the renderer, which produces the
photo / depth / surface-normal triptych.
"""
from __future__ import annotations

import os
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
from PIL import Image

from ..registry import DATASETS
from .base import RGB3D, ADDataset, ADSample
from .image_ad import _list_images, _load_mask, _load_rgb
from .render import build_renderer


def _load_xyz(path: str) -> np.ndarray:
    """(H, W, 3) float32 organised point cloud."""
    try:
        import tifffile  # optional, but the fastest correct reader for these files

        arr = tifffile.imread(path)
    except Exception:
        arr = np.asarray(Image.open(path))
    arr = np.asarray(arr, dtype=np.float32)
    if arr.ndim == 2:
        arr = np.stack([np.zeros_like(arr), np.zeros_like(arr), arr], axis=-1)
    return arr


@DATASETS.register("mvtec_3d")
class MVTec3DDataset(ADDataset):
    name = "mvtec_3d"
    modality = RGB3D

    def __init__(
        self,
        root: str,
        *,
        split: str = "test",
        categories: Optional[Sequence[str]] = None,
        canvas_size: int = 448,
        text_bank: Optional[Dict[str, Dict[str, Any]]] = None,
    ) -> None:
        self.root = os.path.expanduser(root)
        self.split = split
        self.canvas_size = canvas_size
        self.text_bank = text_bank or {}
        self.renderer = build_renderer(RGB3D, canvas_size)
        self.categories = list(categories) if categories else sorted(
            d for d in (os.listdir(self.root) if os.path.isdir(self.root) else [])
            if os.path.isdir(os.path.join(self.root, d, "train"))
        )
        self.items = self._index()

    def _index(self) -> List[Dict[str, Any]]:
        items: List[Dict[str, Any]] = []
        self._normal_pool: Dict[str, List[str]] = {}
        for cat in self.categories:
            cdir = os.path.join(self.root, cat)
            self._normal_pool[cat] = _list_images(os.path.join(cdir, "train", "good", "rgb"))
            sdir = os.path.join(cdir, self.split)
            if not os.path.isdir(sdir):
                continue
            for defect in sorted(os.listdir(sdir)):
                ddir = os.path.join(sdir, defect)
                if not os.path.isdir(os.path.join(ddir, "rgb")):
                    continue
                is_normal = defect.lower() == "good"
                for rgb_path in _list_images(os.path.join(ddir, "rgb")):
                    stem = os.path.splitext(os.path.basename(rgb_path))[0]
                    xyz = self._sibling(ddir, "xyz", stem)
                    gt = self._sibling(ddir, "gt", stem)
                    items.append({
                        "rgb": rgb_path, "xyz": xyz, "category": cat, "defect": defect,
                        "label": 0 if is_normal else 1, "key": "{}/{}".format(defect, stem),
                        "masks": [] if (is_normal or gt is None) else [gt],
                    })
        return items

    @staticmethod
    def _sibling(ddir: str, sub: str, stem: str) -> Optional[str]:
        for ext in (".tiff", ".tif", ".png", ".exr"):
            p = os.path.join(ddir, sub, stem + ext)
            if os.path.exists(p):
                return p
        return None

    def normal_pool(self, category: str) -> List[str]:
        return self._normal_pool.get(category, [])

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int) -> ADSample:
        it = self.items[idx]
        rgb = _load_rgb(it["rgb"])
        if it["xyz"]:
            xyz = _load_xyz(it["xyz"])
            depth = xyz[..., 2]
        else:  # RGB-only fallback keeps the loader usable on partial downloads
            xyz = np.zeros(rgb.shape[:2] + (3,), dtype=np.float32)
            depth = np.zeros(rgb.shape[:2], dtype=np.float32)

        canvas, extra, loc = self.renderer({"rgb": rgb, "depth": depth})
        mask = (_load_mask(it["masks"], rgb.shape[:2]) if it["label"] == 1 and it["masks"]
                else np.zeros(rgb.shape[:2], dtype=np.uint8) if it["label"] == 0 else None)

        text = dict(self.text_bank.get(it["category"], {}))
        text.setdefault("object", it["category"].replace("_", " "))
        text.update(extra)

        return ADSample(
            uid="{}/{}/{}".format(self.name, it["category"], it["key"]),
            modality=RGB3D,
            dataset=self.name,
            category=it["category"],
            canvas=canvas,
            text=text,
            raw={"depth": depth.astype(np.float32), "xyz": xyz},
            label=it["label"],
            mask=mask,
            meta={"path": it["rgb"], "defect": it["defect"],
                  "orig_hw": rgb.shape[:2], "locators": loc},
        )
