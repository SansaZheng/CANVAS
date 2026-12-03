"""BMAD medical anomaly-detection splits (Bao et al., 2024).

BMAD re-packages six public medical corpora into the MVTec folder convention,
so the loader is thin - but the reason these datasets are in our table is not
convenience.  They are the only benchmarks here where "normal" is defined by a
*clinician*, the anomalies are real pathology rather than manufacturing defects,
and the appearance gap from CLIP's pre-training distribution is enormous.  A
zero-shot method that only ever ran on MVTec-AD and VisA has not been tested.

Layout (identical for every split)::

    <root>/<split_name>/
        train/good/*.png
        test/good/*.png
        test/Ungood/*.png
        ground_truth/Ungood/*.png       (segmentation splits only)

RESC / BrainMRI / LiverCT ship pixel masks; the classification-only splits
(OCT2017, ChestXray, Camelyon) do not, and we report image-level metrics only
for those rather than inventing a mask.
"""
from __future__ import annotations

import os
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

from ..registry import DATASETS
from .base import IMAGE
from .image_ad import _ImageBase, _list_images

#: our dataset key -> the folder names the BMAD release actually uses
BMAD_SPLITS = {
    "brainmri": ("Brain", "BraTS2021", "Brain_AD"),
    "liverct": ("Liver", "LiverCT", "Liver_AD"),
    "resc": ("Retina_RESC", "RESC", "Retinal_RESC", "RESC_AD"),
    "oct2017": ("Retina_OCT2017", "OCT2017"),
    "chestxray": ("Chest", "RSNA", "Chest_AD"),
    "camelyon": ("Camelyon16", "Histopathology"),
    "his": ("Histopathology", "HIS"),
}

SEGMENTATION_SPLITS = ("brainmri", "liverct", "resc")

#: class-folder name -> binary label
_NORMAL_NAMES = ("good", "normal", "ok")


def _img_and_label_dirs(class_dir: str) -> Tuple[str, Optional[str]]:
    """BMAD stores a class either as flat files or as `img/` + `label/`.

    `train/good` is flat in the released archive while `test/good` and
    `test/Ungood` are split into `img/` and `label/`; handling both keeps one
    loader for the whole benchmark instead of a per-split special case.
    """
    img = os.path.join(class_dir, "img")
    if os.path.isdir(img):
        lab = os.path.join(class_dir, "label")
        return img, (lab if os.path.isdir(lab) else None)
    return class_dir, None


class BMADDataset(_ImageBase):
    """One BMAD split.  `root` may point at the split directory itself or at the
    BMAD root, in which case we resolve the split by its known folder names."""

    modality = IMAGE

    def __init__(self, root: str, name: str = "brainmri", **kw: Any) -> None:
        self.name = name
        root = os.path.expanduser(root)
        if not os.path.isdir(os.path.join(root, "train")):
            for alias in BMAD_SPLITS.get(name, ()):
                cand = os.path.join(root, alias)
                if os.path.isdir(os.path.join(cand, "train")):
                    root = cand
                    break
        super().__init__(root, **kw)

    def _discover_categories(self) -> List[str]:
        return [self.name]

    def _index(self) -> List[Dict[str, Any]]:
        cat = self.name
        tr_img, _ = _img_and_label_dirs(os.path.join(self.root, "train", "good"))
        self._normal_pool = {cat: _list_images(tr_img)}

        items: List[Dict[str, Any]] = []
        sdir = os.path.join(self.root, self.split)
        if not os.path.isdir(sdir):
            return items
        for cls in sorted(os.listdir(sdir)):
            cdir = os.path.join(sdir, cls)
            if not os.path.isdir(cdir):
                continue
            is_normal = cls.lower() in _NORMAL_NAMES
            img_dir, lab_dir = _img_and_label_dirs(cdir)
            for p in _list_images(img_dir):
                stem = os.path.basename(p)
                masks: List[str] = []
                if not is_normal and lab_dir and cat in SEGMENTATION_SPLITS:
                    cand = os.path.join(lab_dir, stem)
                    if os.path.exists(cand):
                        masks = [cand]
                items.append({"path": p, "category": cat, "defect": cls,
                              "label": 0 if is_normal else 1,
                              "key": "{}/{}".format(cls, os.path.splitext(stem)[0]),
                              "masks": masks})
        return items


for _k in BMAD_SPLITS:
    DATASETS.register(_k)(lambda root, _n=_k, **kw: BMADDataset(root, name=_n, **kw))
