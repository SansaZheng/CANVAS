"""Metric invariants.  These are the checks that caught real bugs, so they stay.

Run: `python -m pytest tests -q`  (or `python tests/test_metrics.py`)
"""
from __future__ import annotations

import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))

from canvasad.metrics import (aupro, average_precision, connected_components,
                              f1_max, roc_auc)


def test_roc_auc_matches_closed_form():
    # perfectly separable -> 1.0, reversed -> 0.0, constant -> 0.5
    y = np.r_[np.zeros(50), np.ones(50)]
    assert abs(roc_auc(y, y) - 1.0) < 1e-12
    assert abs(roc_auc(y, -y) - 0.0) < 1e-12
    assert abs(roc_auc(y, np.zeros(100)) - 0.5) < 1e-12


def test_roc_auc_handles_ties():
    # every score tied -> 0.5 exactly (average ranks), not nan or 1.0
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 500)
    assert abs(roc_auc(y, np.ones(500)) - 0.5) < 1e-12


def test_roc_auc_degenerate_returns_nan():
    assert np.isnan(roc_auc(np.zeros(10), np.arange(10)))
    assert np.isnan(roc_auc(np.ones(10), np.arange(10)))


def test_ap_and_f1_bounds():
    rng = np.random.default_rng(1)
    y = rng.integers(0, 2, 400)
    s = rng.normal(y, 1.0)
    for fn in (average_precision, f1_max):
        v = fn(y, s)
        assert 0.0 <= v <= 1.0
    assert abs(average_precision(y, y.astype(float)) - 1.0) < 1e-12
    assert abs(f1_max(y, y.astype(float)) - 1.0) < 1e-12


def test_connected_components_8_connectivity():
    m = np.zeros((20, 20), np.uint8)
    m[2:5, 2:5] = 1                       # region A
    m[10:14, 10:16] = 1                   # region B
    m[6, 6] = 1                           # diagonal-touching A? no - separate
    lab, n = connected_components(m)
    assert n == 3, n
    m2 = np.zeros((6, 6), np.uint8)
    m2[1, 1] = 1
    m2[2, 2] = 1                          # diagonal neighbour -> one region under 8-conn
    assert connected_components(m2)[1] == 1


def _toy_masks_and_maps(seed=0):
    rng = np.random.default_rng(seed)
    masks, maps = [], []
    for i in range(12):
        m = np.zeros((64, 64), np.uint8)
        if i % 2 == 0:
            m[10:20, 12:26] = 1
            m[40:46, 40:50] = 1
        masks.append(m)
        maps.append(rng.normal(0, 1, (64, 64)) + 3.0 * m)
    return masks, maps


def test_aupro_bounds():
    masks, maps = _toy_masks_and_maps()
    assert abs(aupro(masks, [m.astype(float) for m in masks]) - 1.0) < 1e-9
    rng = np.random.default_rng(7)
    rnd = aupro(masks, [rng.normal(0, 1, (64, 64)) for _ in masks])
    assert 0.05 < rnd < 0.30, rnd          # chance level for fpr_limit=0.3


def test_aupro_is_invariant_to_monotone_rescaling():
    """The bug this catches: a conformal p-value map is near-binary, and an
    AUPRO implementation that puts its thresholds on a uniform *score* grid
    silently returns nan or a wrong value for it."""
    masks, maps = _toy_masks_and_maps()
    a = aupro(masks, maps)
    squashed = [1.0 / (1.0 + np.exp(-3 * m)) for m in maps]          # monotone
    saturated = [(m > 1.6).astype(float) + 1e-6 * m for m in maps]   # near-binary, monotone
    assert abs(aupro(masks, squashed) - a) < 1e-6
    assert abs(aupro(masks, saturated) - a) < 1e-6


def test_aupro_no_regions_is_nan():
    masks = [np.zeros((16, 16), np.uint8) for _ in range(3)]
    maps = [np.random.default_rng(0).normal(0, 1, (16, 16)) for _ in range(3)]
    assert np.isnan(aupro(masks, maps))


if __name__ == "__main__":
    for k, v in sorted(list(globals().items())):
        if k.startswith("test_"):
            v()
            print("ok", k)
    print("all metric tests passed")
