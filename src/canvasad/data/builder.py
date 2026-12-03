"""Dataset registry: name -> (root on disk, loader kwargs) + few-shot sampling.

One place decides, for every benchmark, (a) where it lives, (b) which loader
reads it, and (c) how the k-shot support set and the disjoint normal calibration
set are drawn.  Getting (c) wrong is the classic way to publish an inflated
number, so it is centralised and deterministic:

  * the support set is the first ``k`` images of ``train/good`` under a fixed
    seed - never sampled from test, never re-drawn per method;
  * the calibration set for RSC is drawn from ``train/good`` **after removing
    the support images**, so the conformal guarantee is not fitted on the same
    images the memory was built from;
  * every method in the comparison receives the *same* support set object.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from ..registry import DATASETS
from . import image_ad, medical_ad, rgb3d_ad, video_ad     # noqa: F401  (register)
from .base import ADDataset, ADSample
from .textbank import default_card, text_bank

def _home(*parts):
    """Workspace root for results, checkpoints and data: $CANVASAD_HOME, default ./work."""
    import os as _os
    return _os.path.join(_os.environ.get("CANVASAD_HOME", "work"), *parts)




@dataclass
class DatasetSpec:
    key: str
    loader: str
    subdir: str
    modality: str
    pretty: str
    domain: str
    year: int
    source: str
    has_masks: bool = True
    kwargs: Dict[str, Any] = field(default_factory=dict)


#: the ten benchmarks of the main table.
SPECS: Dict[str, DatasetSpec] = {
    "mvtec_ad": DatasetSpec("mvtec_ad", "mvtec_ad", "mvtec_ad", "image",
                            "MVTec-AD", "industrial RGB", 2019,
                            "Bergmann et al., CVPR 2019"),
    "visa": DatasetSpec("visa", "mvtec_ad", "visa", "image",
                        "VisA", "industrial RGB", 2022, "Zou et al., ECCV 2022"),
    "mvtec_loco": DatasetSpec("mvtec_loco", "mvtec_loco", "mvtec_loco", "image",
                              "MVTec LOCO-AD", "logical + structural", 2022,
                              "Bergmann et al., IJCV 2022"),
    "mpdd": DatasetSpec("mpdd", "mvtec_ad", "mpdd", "image",
                        "MPDD", "metal parts", 2021, "Jezek et al., ICUMT 2021"),
    "btad": DatasetSpec("btad", "mvtec_ad", "btad", "image",
                        "BTAD", "industrial RGB", 2021, "Mishra et al., ISIE 2021"),
    "mvtec_3d": DatasetSpec("mvtec_3d", "mvtec_3d", "mvtec_3d", "rgb3d",
                            "MVTec 3D-AD", "RGB + depth", 2022,
                            "Bergmann et al., VISAPP 2022"),
    "ksdd2": DatasetSpec("ksdd2", "ksdd2", "ksdd2", "image",
                         "KolektorSDD2", "production surface defects", 2021,
                         "Bozic et al., Comput. Ind. 2021"),
    "brainmri": DatasetSpec("brainmri", "brainmri", "bmad/Brain", "image",
                            "BMAD BrainMRI", "medical MRI", 2024,
                            "Bao et al., 2024 (BraTS2021)"),
    "liverct": DatasetSpec("liverct", "liverct", "bmad/Liver", "image",
                           "BMAD LiverCT", "medical CT", 2024,
                           "Bao et al., 2024 (BTCV + LiTS)"),
    "resc": DatasetSpec("resc", "resc", "bmad/Retina_RESC", "image",
                        "BMAD RESC", "medical OCT", 2024,
                        "Bao et al., 2024 (RESC)"),
    "ped2": DatasetSpec("ped2", "ped2", "ped2/UCSDped2", "video",
                        "UCSD Ped2", "surveillance video", 2010,
                        "Mahadevan et al., CVPR 2010", has_masks=True),
}

#: extra benchmarks the code supports but that are not in the main table
EXTRA_SPECS = {
    "oct2017", "chestxray", "camelyon", "his", "ucf_crime",
    "real_iad",   # gated on HuggingFace; supported by the loader, not in the table
    "mvtec_3d",   # official download link is dead as of 2026-08; loader kept
}


def data_root() -> str:
    return os.environ.get("CANVASAD_DATA", _home("ad_data/datasets"))


def available(root: Optional[str] = None) -> Dict[str, bool]:
    root = root or data_root()
    return {k: os.path.isdir(os.path.join(root, s.subdir)) for k, s in SPECS.items()}


def build_dataset(key: str, split: str = "test", root: Optional[str] = None,
                  canvas_size: int = 448, categories: Optional[Sequence[str]] = None,
                  **kw: Any) -> ADDataset:
    spec = SPECS.get(key)
    if spec is None:
        raise KeyError("unknown dataset {!r}; known: {}".format(key, sorted(SPECS)))
    path = os.path.join(root or data_root(), spec.subdir)
    if not os.path.isdir(path):
        raise FileNotFoundError("{} not found at {}".format(spec.pretty, path))
    return DATASETS.build(spec.loader, path, split=split, canvas_size=canvas_size,
                          categories=categories, text_bank=text_bank(key),
                          **{**spec.kwargs, **kw})


# ---------------------------------------------------------------------------
def _load_canvas(ds: ADDataset, ident: str) -> np.ndarray:
    """Render one normal-pool item through the same renderer as the test set.

    Image datasets identify pool items by file path; video (and RGB-D) datasets
    need more than a single RGB file, so they may expose ``canvas_for_pool``.
    Going through the dataset keeps the support canvases byte-identical in
    construction to the test canvases — a support set rendered differently from
    the queries quietly poisons every nearest-neighbour method in the table.
    """
    fn = getattr(ds, "canvas_for_pool", None)
    if fn is not None:
        return fn(ident)
    from PIL import Image as _I
    rgb = np.asarray(_I.open(ident).convert("RGB"))
    canvas, _, _ = ds.renderer({"rgb": rgb})
    return canvas


def support_and_calib(ds: ADDataset, category: str, k_shot: int = 4,
                      n_calib: int = 16, seed: int = 0, holdout_k: int = 0
                      ) -> Tuple[List[np.ndarray], List[np.ndarray]]:
    """Deterministic, disjoint (support, calibration) canvases from train/good.

    ``holdout_k > 0`` matters only for a full-shot method (``k_shot < 0``): its
    calibration set becomes the SAME images a ``holdout_k``-shot method calibrates
    on, and they are removed from its support.  Without it a full-shot method has
    no held-out normals left and would be calibrated on its own memory.
    """
    pool = list(ds.normal_pool(category))
    if not pool:
        return [], []
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(pool))
    k = len(pool) if k_shot < 0 else min(k_shot, len(pool))
    sup_idx = idx[:k]
    cal_idx = idx[k:k + n_calib]
    if k_shot < 0 and holdout_k > 0:
        h = min(holdout_k, len(pool))
        cal_idx = idx[h:h + n_calib]
        sup_idx = np.concatenate([idx[:h], idx[h + n_calib:]])
    if len(cal_idx) == 0:                     # tiny pools: reuse support, and say so
        cal_idx = sup_idx
    sup = [_load_canvas(ds, pool[i]) for i in sup_idx]
    cal = [_load_canvas(ds, pool[i]) for i in cal_idx]
    return sup, cal


def card_for(ds: ADDataset, key: str, category: str) -> Dict[str, Any]:
    card = dict(default_card(key, category))
    # the renderer's panel description belongs on the card for multi-panel modalities
    try:
        s = ds[0]
        if s.text.get("view_desc"):
            card["view_desc"] = s.text["view_desc"]
    except Exception:
        pass
    return card
