"""One evaluation loop, used by CANVAS and by every baseline.

The loop is intentionally boring - fit per category on normals only, predict on
the test split, project each map onto the native ground-truth granularity, then
hand everything to :mod:`canvasad.metrics`.  All the protocol decisions that
usually differ silently between papers are made explicit here and logged into
the result JSON:

  * ``k_shot``          - support size (``-1`` = full normal pool, PatchCore's setting)
  * ``canvas_size``     - render resolution, identical for every method
  * ``unified``         - if true, image scores are pooled across categories into
                          ONE population before computing image metrics.  This is
                          the protocol where component 3 is supposed to help, and
                          it is reported next to the per-category protocol rather
                          than instead of it.
  * ``pixel_subsample`` - pixel metrics on every image would be ~10^9 values per
                          dataset; we score on a fixed 256x256 grid, which is what
                          the reference implementations do too.
"""
from __future__ import annotations

import json
import os
import time
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from ..data.base import ADSample
from ..data.builder import SPECS, build_dataset, card_for, support_and_calib
from ..metrics import image_metrics, pixel_metrics, roc_auc, summarize


def _resize_map(m: np.ndarray, hw: Tuple[int, int]) -> np.ndarray:
    from PIL import Image
    if m.shape == tuple(hw):
        return m
    return np.asarray(Image.fromarray(m.astype(np.float32), mode="F")
                      .resize((hw[1], hw[0]), Image.BILINEAR))


def _warn_if_inverted(cat: str, m: Dict[str, float],
                      progress: Optional[Callable[[str], None]]) -> None:
    """Flag the signature of an inverted image score.

    A method whose *map* is clearly informative (pixel AUROC well above chance)
    but whose *image* score is clearly anti-informative (well below chance) is
    almost never a weak method - it is a sign that the image-level head is wired
    backwards.  Two baselines in this repo failed exactly this way (AdaCLIP's
    unbounded prompt offset, AnomalyCLIP's non-CLS-aligned prompts), and both
    were found by eye long after the runs had finished.  Now the harness says so
    while the sweep is still running.
    """
    i, p = m.get("I-AUROC"), m.get("P-AUROC")
    if progress is None or i is None or i != i:
        return
    if i < 45.0 and (p is None or p != p or p > 60.0):
        progress("  !! {}: image AUROC {:.1f} is below chance while the map is "
                 "{}; the image-level head is probably inverted".format(
                     cat, i, "unavailable" if (p is None or p != p) else "{:.1f}".format(p)))


def evaluate_dataset(
    model: Any,
    key: str,
    *,
    split: str = "test",
    k_shot: int = 4,
    n_calib: int = 16,
    canvas_size: int = 448,
    categories: Optional[Sequence[str]] = None,
    pixel_grid: int = 256,
    max_per_category: Optional[int] = None,
    with_pro: bool = True,
    unified: bool = True,
    seed: int = 0,
    calib_holdout_k: int = 0,
    progress: Optional[Callable[[str], None]] = None,
) -> Dict[str, Any]:
    t0 = time.time()
    ds = build_dataset(key, split=split, canvas_size=canvas_size, categories=categories)
    cats = list(ds.categories)
    per_cat: Dict[str, Dict[str, float]] = {}
    pooled_scores: List[float] = []
    pooled_labels: List[int] = []
    # Per-sample scores are kept so that anything needing the raw score
    # population - a cross-DATASET unified protocol, a paired significance test
    # against another method, a shot-scaling curve - can be computed afterwards
    # without re-running the model.
    samples: List[Dict[str, Any]] = []
    n_seen = 0

    by_cat: Dict[str, List[int]] = {c: [] for c in cats}
    for i in range(len(ds)):
        c = ds.items[i]["category"] if hasattr(ds, "items") else ds[i].category
        if c in by_cat:
            by_cat[c].append(i)

    for cat in cats:
        idxs = by_cat.get(cat, [])
        if max_per_category and len(idxs) > max_per_category:
            # deterministic *stratified* subsample: taking the first N would take
            # them all from one defect folder and leave a category with no
            # normals (or no anomalies), which silently produces AUROC = nan
            lab = np.array([int(ds.items[i]["label"]) for i in idxs]) if hasattr(ds, "items") \
                else np.array([int(ds[i].label) for i in idxs])
            rng = np.random.default_rng(seed)
            keep = []
            for v in (0, 1):
                pos = np.flatnonzero(lab == v)
                if pos.size == 0:
                    continue
                n = max(int(round(max_per_category * pos.size / len(idxs))), 1)
                keep += [idxs[j] for j in rng.permutation(pos)[:n]]
            idxs = sorted(keep)
        if not idxs:
            continue
        sup, cal = support_and_calib(ds, cat, k_shot=k_shot, n_calib=n_calib, seed=seed,
                                     holdout_k=calib_holdout_k)
        if not sup:
            if progress:
                progress("  {}: no normal pool, skipped".format(cat))
            continue
        model.fit_category(cat, sup, card_for(ds, key, cat), cal)

        labels, scores, masks, maps = [], [], [], []
        for i in idxs:
            s = ds[i]
            out = model.predict(s)
            labels.append(int(s.label))
            scores.append(float(out["score"]))
            samples.append({"uid": s.uid, "category": cat, "label": int(s.label),
                            "score": float(out["score"]),
                            "score_raw": float(out.get("score_raw", out["score"]))})
            if s.mask is not None and s.granularity == "pixel":
                gt = _resize_map(s.mask.astype(np.float32), (pixel_grid, pixel_grid)) > 0.5
                pm = _resize_map(np.asarray(out["map"], np.float32), (pixel_grid, pixel_grid))
                masks.append(gt.astype(np.uint8))
                maps.append(pm)
            elif s.mask is not None:
                masks.append(np.asarray(s.mask, np.uint8))
                maps.append(np.asarray(
                    model.project(out["map"], s) if hasattr(model, "project")
                    else out["map"], np.float32))
            n_seen += 1

        m = dict(image_metrics(labels, scores))
        if masks and masks[0].ndim == 2:
            m.update(pixel_metrics(masks, maps, with_pro=with_pro))
        elif masks:
            y = np.concatenate([np.asarray(x).ravel() for x in masks])
            p = np.concatenate([np.asarray(x).ravel() for x in maps])
            m["F-AUROC"] = roc_auc(y, p) * 100
        per_cat[cat] = m
        pooled_scores += scores
        pooled_labels += labels
        _warn_if_inverted(cat, m, progress)
        if progress:
            progress("  {:16s} n={:4d}  ".format(cat, len(idxs))
                     + "  ".join("{}={:.1f}".format(k, v) for k, v in m.items()))

    res: Dict[str, Any] = {
        "dataset": key,
        "pretty": SPECS[key].pretty if key in SPECS else key,
        "per_category": per_cat,
        "mean": summarize(per_cat),
        "n_samples": n_seen,
        "n_categories": len(per_cat),
        "protocol": {"k_shot": k_shot, "n_calib": n_calib, "calib_holdout_k": calib_holdout_k,
                     "canvas_size": canvas_size,
                     "pixel_grid": pixel_grid, "split": split, "seed": seed,
                     "max_per_category": max_per_category, "with_pro": with_pro},
        "seconds": round(time.time() - t0, 1),
        "samples": samples,
    }
    if unified and len(per_cat) > 1:
        # one score population across every category - the protocol where a
        # cross-category calibration (component 3) can actually show up
        res["unified"] = image_metrics(pooled_labels, pooled_scores)
    return res


def save(res: Dict[str, Any], path: str) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(res, fh, indent=2, ensure_ascii=False, default=float)
