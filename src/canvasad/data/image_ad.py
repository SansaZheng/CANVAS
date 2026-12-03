"""2-D image benchmarks: MVTec-AD, MVTec LOCO, VisA, Real-IAD, and the three
BMAD medical splits (BrainMRI / LiverCT / RESC).

All of them ship *real* anomalies with human-drawn pixel masks — no synthetic
corruption is used at evaluation time anywhere in this repo.  Synthetic defects
appear only in `canvasad.data.synth`, and only on the training split, because
every one of these benchmarks trains on normal images alone.
"""
from __future__ import annotations

import csv
import json
import os
import re
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image

from ..registry import DATASETS
from .base import IMAGE, ADDataset, ADSample
from .render import build_renderer

IMG_EXT = (".png", ".jpg", ".jpeg", ".JPG", ".JPEG", ".PNG", ".bmp", ".tif", ".tiff")


def _list_images(d: str) -> List[str]:
    if not os.path.isdir(d):
        return []
    return sorted(os.path.join(d, f) for f in os.listdir(d) if f.endswith(IMG_EXT))


def _load_rgb(path: str) -> np.ndarray:
    return np.asarray(Image.open(path).convert("RGB"))


def _load_mask(paths: Sequence[str], hw: Tuple[int, int]) -> np.ndarray:
    """Union of one or more binary masks, resized to the image resolution.
    MVTec LOCO stores several masks per anomalous image (one per violated
    constraint), so the union is the correct ground truth there."""
    m = np.zeros(hw, dtype=np.uint8)
    for p in paths:
        if not os.path.exists(p):
            continue
        g = Image.open(p).convert("L")
        if g.size != (hw[1], hw[0]):
            g = g.resize((hw[1], hw[0]), Image.NEAREST)
        m |= (np.asarray(g) > 0).astype(np.uint8)
    return m


class _ImageBase(ADDataset):
    modality = IMAGE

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
        self.renderer = build_renderer(IMAGE, canvas_size)
        self.categories = list(categories) if categories else self._discover_categories()
        self.items: List[Dict[str, Any]] = self._index()

    # -- to be provided by subclasses ------------------------------------
    def _discover_categories(self) -> List[str]:
        raise NotImplementedError

    def _index(self) -> List[Dict[str, Any]]:
        raise NotImplementedError

    # -- shared -----------------------------------------------------------
    def __len__(self) -> int:
        return len(self.items)

    def normal_pool(self, category: str) -> List[str]:
        """Image paths usable as few-shot support (always from `train/good`)."""
        return self._normal_pool.get(category, [])

    def __getitem__(self, idx: int) -> ADSample:
        it = self.items[idx]
        rgb = _load_rgb(it["path"])
        canvas, extra, loc = self.renderer({"rgb": rgb})
        mask = None
        if it["label"] == 1 and it["masks"]:
            mask = _load_mask(it["masks"], rgb.shape[:2])
        elif it["label"] == 0:
            mask = np.zeros(rgb.shape[:2], dtype=np.uint8)

        bank = self.text_bank.get(it["category"], {})
        text = dict(bank)
        text.setdefault("object", it["category"].replace("_", " "))
        text.update(extra)

        return ADSample(
            uid="{}/{}/{}".format(self.name, it["category"], it["key"]),
            modality=IMAGE,
            dataset=self.name,
            category=it["category"],
            canvas=canvas,
            text=text,
            raw={},
            label=it["label"],
            mask=mask,
            meta={"path": it["path"], "defect": it.get("defect", "good"),
                  "orig_hw": rgb.shape[:2], "locators": loc},
        )


class MVTecStyleDataset(_ImageBase):
    """`<root>/<category>/{train,test}/<defect>/*.png` + `ground_truth/<defect>/`.

    Covers MVTec-AD, MVTec LOCO AD, and the BMAD medical benchmarks, which all
    reuse this layout.  LOCO's per-image mask *directories* are handled too.
    """

    def __init__(self, root: str, name: str = "mvtec_ad", **kw: Any) -> None:
        self.name = name
        super().__init__(root, **kw)

    def _discover_categories(self) -> List[str]:
        if not os.path.isdir(self.root):
            return []
        return sorted(
            d for d in os.listdir(self.root)
            if os.path.isdir(os.path.join(self.root, d, "train"))
        )

    def _index(self) -> List[Dict[str, Any]]:
        items: List[Dict[str, Any]] = []
        self._normal_pool: Dict[str, List[str]] = {}
        for cat in self.categories:
            cdir = os.path.join(self.root, cat)
            self._normal_pool[cat] = _list_images(os.path.join(cdir, "train", "good"))
            sdir = os.path.join(cdir, self.split)
            if not os.path.isdir(sdir):
                continue
            for defect in sorted(os.listdir(sdir)):
                ddir = os.path.join(sdir, defect)
                if not os.path.isdir(ddir):
                    continue
                # BMAD spells the anomalous class "Ungood"; MVTec spells normal "good"
                is_normal = defect.lower() in ("good", "ok", "normal")
                for p in _list_images(ddir):
                    stem = os.path.splitext(os.path.basename(p))[0]
                    items.append({
                        "path": p, "category": cat, "defect": defect,
                        "label": 0 if is_normal else 1,
                        "key": "{}/{}".format(defect, stem),
                        "masks": [] if is_normal else self._masks_for(cdir, defect, stem),
                    })
        return items

    @staticmethod
    def _masks_for(cdir: str, defect: str, stem: str) -> List[str]:
        gt = os.path.join(cdir, "ground_truth", defect)
        # MVTec LOCO: ground_truth/<defect>/<stem>/000.png, 001.png, ...
        sub = os.path.join(gt, stem)
        if os.path.isdir(sub):
            return _list_images(sub)
        cands = [os.path.join(gt, stem + suf) for suf in ("_mask.png", ".png", "_mask.jpg", ".jpg")]
        return [c for c in cands if os.path.exists(c)][:1]


for _key in ("mvtec_ad", "mvtec_loco"):  # medical splits live in medical_ad.py
    # bound at definition time; every one of these ships the same folder layout
    DATASETS.register(_key)(
        lambda root, _n=_key, **kw: MVTecStyleDataset(root, name=_n, **kw)
    )


@DATASETS.register("visa")
class VisADataset(_ImageBase):
    """VisA ships a `split_csv/1cls.csv` manifest — we follow it verbatim so the
    train/test partition matches every published number on this benchmark."""

    name = "visa"

    def __init__(self, root: str, csv_name: str = "split_csv/1cls.csv", **kw: Any) -> None:
        self.csv_path = os.path.join(os.path.expanduser(root), csv_name)
        super().__init__(root, **kw)

    def _rows(self) -> List[Dict[str, str]]:
        if not os.path.exists(self.csv_path):
            return []
        with open(self.csv_path, newline="", encoding="utf-8") as fh:
            return list(csv.DictReader(fh))

    def _discover_categories(self) -> List[str]:
        return sorted({r["object"] for r in self._rows()})

    def _index(self) -> List[Dict[str, Any]]:
        items: List[Dict[str, Any]] = []
        self._normal_pool: Dict[str, List[str]] = {c: [] for c in self.categories}
        cats = set(self.categories)
        for r in self._rows():
            cat = r["object"]
            if cat not in cats:
                continue
            path = os.path.join(self.root, r["image"])
            if r["split"] == "train":
                self._normal_pool[cat].append(path)
                if self.split != "train":
                    continue
            elif self.split != r["split"]:
                continue
            label = 0 if r["label"].lower() in ("normal", "good", "0") else 1
            mask = r.get("mask", "").strip()
            items.append({
                "path": path, "category": cat, "defect": r["label"],
                "label": label, "key": os.path.splitext(os.path.basename(r["image"]))[0],
                "masks": [os.path.join(self.root, mask)] if (label and mask) else [],
            })
        return items


@DATASETS.register("real_iad")
class RealIADDataset(_ImageBase):
    """Real-IAD (CVPR'24): 30 objects x 5 camera views, 151k images.

    We keep the view id in `meta` so the multi-view protocol (fuse the five
    views of one physical part into one decision) can be evaluated as well as
    the standard single-view one.
    """

    name = "real_iad"

    def __init__(self, root: str, json_dir: str = "realiad_jsons", **kw: Any) -> None:
        self.json_dir = os.path.join(os.path.expanduser(root), json_dir)
        super().__init__(root, **kw)

    def _discover_categories(self) -> List[str]:
        if not os.path.isdir(self.json_dir):
            return []
        return sorted(os.path.splitext(f)[0] for f in os.listdir(self.json_dir)
                      if f.endswith(".json"))

    def _index(self) -> List[Dict[str, Any]]:
        items: List[Dict[str, Any]] = []
        self._normal_pool: Dict[str, List[str]] = {}
        for cat in self.categories:
            jp = os.path.join(self.json_dir, cat + ".json")
            if not os.path.exists(jp):
                continue
            with open(jp, encoding="utf-8") as fh:
                meta = json.load(fh)
            self._normal_pool[cat] = [
                os.path.join(self.root, r["image_path"]) for r in meta.get("train", [])
            ]
            for r in meta.get(self.split, []):
                label = int(r.get("anomaly_class", "OK") != "OK")
                mask = r.get("mask_path") or ""
                items.append({
                    "path": os.path.join(self.root, r["image_path"]),
                    "category": cat,
                    "defect": r.get("anomaly_class", "OK"),
                    "label": label,
                    "key": r["image_path"],
                    "masks": [os.path.join(self.root, mask)] if (label and mask) else [],
                })
        return items

    def __getitem__(self, idx: int) -> ADSample:
        s = super().__getitem__(idx)
        m = re.search(r"_C(\d)_", os.path.basename(s.meta["path"]))
        s.meta["view_id"] = int(m.group(1)) if m else 0
        # physical part id = image key without the camera suffix; used by the
        # multi-view protocol to pool the five views of the same object
        s.meta["part_id"] = re.sub(r"_C\d_.*$", "", os.path.basename(s.meta["path"]))
        return s


@DATASETS.register("ksdd2")
class KolektorSDD2Dataset(_ImageBase):
    """KolektorSDD2 (Bozic et al., Computers in Industry 2021).

    Real production-line surface defects on electrical commutators, with
    hand-drawn pixel masks, shipped as a flat `train/` + `test/` pair of
    `NNNNN.png` / `NNNNN_GT.png`.  An item is anomalous iff its GT mask has any
    positive pixel — the dataset carries no separate label file, and deriving
    the label from the mask is what the original benchmark does.

    We keep only defect-free images in the normal pool, so the k-shot support
    and the RSC calibration set stay anomaly-free even though the released
    train split is mixed (it contains 246 defective images).
    """

    name = "ksdd2"

    def _discover_categories(self) -> List[str]:
        return ["commutator"]

    @staticmethod
    def _pairs(d: str) -> List[Tuple[str, str]]:
        if not os.path.isdir(d):
            return []
        out = []
        for f in sorted(os.listdir(d)):
            if not f.endswith(IMG_EXT) or f.endswith(("_GT.png", "_GT.jpg")):
                continue
            stem = os.path.splitext(f)[0]
            gt = os.path.join(d, stem + "_GT.png")
            out.append((os.path.join(d, f), gt if os.path.exists(gt) else ""))
        return out

    @staticmethod
    def _is_defective(gt_path: str) -> bool:
        if not gt_path:
            return False
        return bool(np.asarray(Image.open(gt_path).convert("L")).max() > 0)

    def _index(self) -> List[Dict[str, Any]]:
        cat = "commutator"
        self._normal_pool = {cat: [p for p, g in self._pairs(os.path.join(self.root, "train"))
                                   if not self._is_defective(g)]}
        items: List[Dict[str, Any]] = []
        if self.split != "test":
            return items
        for p, g in self._pairs(os.path.join(self.root, "test")):
            lab = int(self._is_defective(g))
            items.append({"path": p, "category": cat,
                          "defect": "defect" if lab else "good", "label": lab,
                          "key": os.path.splitext(os.path.basename(p))[0],
                          "masks": [g] if lab else []})
        return items
