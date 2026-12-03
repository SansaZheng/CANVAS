"""Evaluation metrics for anomaly detection.

Everything here is numpy-only and follows the definitions used by the papers we
compare against, because a metric implemented "almost right" is the easiest way
to publish a number nobody can reproduce:

  * **I-AUROC / I-AP / I-F1max** — image (or clip / window) level.
  * **P-AUROC / P-AP / P-F1max** — pixel (or frame / step) level, computed over
    the *pooled* population of all pixels of all test images, which is what
    MVTec-AD, VisA and every CLIP-based follow-up report.
  * **AUPRO** — per-region overlap averaged over connected components, integrated
    up to a false-positive rate of 0.3 and rescaled to [0, 1] (Bergmann et al.,
    IJCV 2021).  This is the metric where sloppy implementations differ most.

`AUPRO` needs connected components; we ship a small union-find labeller so the
package keeps working without scipy.
"""
from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

__all__ = ["roc_auc", "average_precision", "f1_max", "aupro", "image_metrics",
           "pixel_metrics", "summarize"]


# ---------------------------------------------------------------------------
# rank-based primitives
# ---------------------------------------------------------------------------
def _as_flat(y: Sequence, s: Sequence) -> Tuple[np.ndarray, np.ndarray]:
    y = np.asarray(y).ravel()
    s = np.asarray(s, dtype=np.float64).ravel()
    if y.shape != s.shape:
        raise ValueError("label/score shape mismatch: {} vs {}".format(y.shape, s.shape))
    return (y > 0).astype(np.int8), np.nan_to_num(s, nan=0.0, posinf=0.0, neginf=0.0)


def roc_auc(y_true: Sequence, y_score: Sequence) -> float:
    """AUROC via the Mann-Whitney U statistic (ties get average ranks)."""
    y, s = _as_flat(y_true, y_score)
    n_pos = int(y.sum())
    n_neg = int(y.size - n_pos)
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    order = np.argsort(s, kind="mergesort")
    s_sorted = s[order]
    ranks = np.empty(s.size, dtype=np.float64)
    i = 0
    while i < s.size:                      # average ranks inside each tie group
        j = i
        while j + 1 < s.size and s_sorted[j + 1] == s_sorted[i]:
            j += 1
        ranks[order[i:j + 1]] = 0.5 * (i + j) + 1.0
        i = j + 1
    return float((ranks[y == 1].sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def _pr_curve(y: np.ndarray, s: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Precision/recall at every distinct threshold, high score first."""
    order = np.argsort(-s, kind="mergesort")
    y = y[order]
    s = s[order]
    tp = np.cumsum(y)
    fp = np.cumsum(1 - y)
    keep = np.r_[np.diff(s) != 0, True]     # last index of each tie group
    tp, fp = tp[keep], fp[keep]
    prec = tp / np.maximum(tp + fp, 1)
    rec = tp / max(int(y.sum()), 1)
    return prec, rec


def average_precision(y_true: Sequence, y_score: Sequence) -> float:
    """AP as the step-wise sum used by sklearn (not trapezoidal interpolation)."""
    y, s = _as_flat(y_true, y_score)
    if y.sum() == 0:
        return float("nan")
    prec, rec = _pr_curve(y, s)
    return float(np.sum(np.diff(np.r_[0.0, rec]) * prec))


def f1_max(y_true: Sequence, y_score: Sequence) -> float:
    """Best achievable F1 over all thresholds (`F1-max`)."""
    y, s = _as_flat(y_true, y_score)
    if y.sum() == 0:
        return float("nan")
    prec, rec = _pr_curve(y, s)
    f1 = 2 * prec * rec / np.maximum(prec + rec, 1e-12)
    return float(np.nanmax(f1))


# ---------------------------------------------------------------------------
# connected components (union-find, 8-connectivity) - avoids a scipy dependency
# ---------------------------------------------------------------------------
def connected_components(mask: np.ndarray) -> Tuple[np.ndarray, int]:
    m = np.asarray(mask) > 0
    try:                      # scipy is ~1000x faster on a 256x256 mask
        from scipy import ndimage
        lab, n = ndimage.label(m, structure=np.ones((3, 3), dtype=np.int8))
        return lab.astype(np.int32), int(n)
    except Exception:
        pass
    h, w = m.shape
    lab = np.zeros((h, w), dtype=np.int32)
    parent: List[int] = [0]

    def find(a: int) -> int:
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[max(ra, rb)] = min(ra, rb)

    nxt = 1
    for i in range(h):
        for j in range(w):
            if not m[i, j]:
                continue
            nb = []
            if i > 0:
                if lab[i - 1, j]:
                    nb.append(lab[i - 1, j])
                if j > 0 and lab[i - 1, j - 1]:
                    nb.append(lab[i - 1, j - 1])
                if j + 1 < w and lab[i - 1, j + 1]:
                    nb.append(lab[i - 1, j + 1])
            if j > 0 and lab[i, j - 1]:
                nb.append(lab[i, j - 1])
            if not nb:
                lab[i, j] = nxt
                parent.append(nxt)
                nxt += 1
            else:
                lab[i, j] = min(nb)
                for x in nb:
                    union(lab[i, j], x)

    remap: Dict[int, int] = {}
    out = np.zeros_like(lab)
    n = 0
    nz = np.argwhere(lab > 0)
    for i, j in nz:
        r = find(int(lab[i, j]))
        if r not in remap:
            n += 1
            remap[r] = n
        out[i, j] = remap[r]
    return out, n


def aupro(masks: Sequence[np.ndarray], maps: Sequence[np.ndarray],
          fpr_limit: float = 0.3, n_thresh: int = 200) -> float:
    """Per-Region Overlap AUC, integrated to `fpr_limit` and normalised.

    PRO(t) = mean over *every ground-truth region in the whole test set* of the
    fraction of that region covered by the binarised prediction.  Averaging over
    regions (not images) is what makes a 5-pixel scratch count as much as a
    half-image contamination, and it is the reason AUPRO is reported at all.

    Thresholds are placed on the **FPR axis** (quantiles of the negative-pixel
    scores) rather than uniformly on the score axis.  A uniform score grid
    silently degenerates whenever the score map is close to bimodal - which is
    exactly what a calibrated p-value map looks like - because the whole
    [0, fpr_limit] range then falls between two adjacent grid points and the
    integral has fewer than two usable samples.
    """
    regions: List[Tuple[int, np.ndarray]] = []
    neg_scores: List[np.ndarray] = []
    for i, (m, p) in enumerate(zip(masks, maps)):
        m = np.asarray(m) > 0
        p = np.asarray(p, dtype=np.float64)
        neg_scores.append(p[~m].ravel())
        if not m.any():
            continue
        lab, n = connected_components(m)
        for k in range(1, n + 1):
            regions.append((i, lab == k))
    if not regions:
        return float("nan")
    neg = np.concatenate([x for x in neg_scores if x.size])
    if neg.size == 0:
        return float("nan")

    fprs = np.linspace(0.0, fpr_limit, n_thresh)
    ths = np.quantile(neg, 1.0 - fprs)          # threshold that realises each FPR
    maps_np = [np.asarray(p, dtype=np.float64) for p in maps]
    pro = np.empty_like(fprs)
    per_region = [maps_np[i][r] for i, r in regions]
    for j, t in enumerate(ths):
        pro[j] = float(np.mean([(v >= t).mean() for v in per_region]))
    return float(np.trapz(pro, fprs) / fpr_limit)


# ---------------------------------------------------------------------------
# bundles
# ---------------------------------------------------------------------------
def image_metrics(labels: Sequence[int], scores: Sequence[float]) -> Dict[str, float]:
    return {
        "I-AUROC": roc_auc(labels, scores) * 100,
        "I-AP": average_precision(labels, scores) * 100,
        "I-F1max": f1_max(labels, scores) * 100,
    }


def pixel_metrics(masks: Sequence[np.ndarray], maps: Sequence[np.ndarray],
                  with_pro: bool = True) -> Dict[str, float]:
    if not masks:
        return {}
    y = np.concatenate([np.asarray(m).ravel() for m in masks])
    s = np.concatenate([np.asarray(p).ravel() for p in maps])
    out = {
        "P-AUROC": roc_auc(y, s) * 100,
        "P-AP": average_precision(y, s) * 100,
        "P-F1max": f1_max(y, s) * 100,
    }
    if with_pro:
        out["AUPRO"] = aupro(masks, maps) * 100
    return out


def summarize(per_category: Dict[str, Dict[str, float]]) -> Dict[str, float]:
    """Unweighted mean over categories - the convention on MVTec/VisA."""
    keys: List[str] = []
    for v in per_category.values():
        for k in v:
            if k not in keys:
                keys.append(k)
    out: Dict[str, float] = {}
    for k in keys:
        vals = [v[k] for v in per_category.values() if k in v and np.isfinite(v[k])]
        out[k] = float(np.mean(vals)) if vals else float("nan")
    return out
