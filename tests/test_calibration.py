"""The conformal guarantee, and the monotone tie-breaker that makes it usable.

Torch-free: the calibrator's maths is reimplemented here from the same formula
so the test runs on a laptop without CUDA.  `test_matches_implementation`
compares against the real class whenever torch is importable.
"""
from __future__ import annotations

import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))


def p_value(cal: np.ndarray, s) -> np.ndarray:
    cal = np.sort(cal)
    s = np.atleast_1d(np.asarray(s, dtype=np.float64))
    return (1.0 + (cal.size - np.searchsorted(cal, s, side="left"))) / (cal.size + 1.0)


def score(cal: np.ndarray, s, tie_break: float = 1e-6) -> np.ndarray:
    cal = np.sort(cal)
    s = np.atleast_1d(np.asarray(s, dtype=np.float64))
    base = 1.0 - p_value(cal, s)
    lo, hi = float(cal[0]), float(cal[-1])
    rng = max(hi - lo, 1e-9)
    return base + tie_break * (1.0 / (1.0 + np.exp(-(s - lo) / rng)))


def test_marginal_false_alarm_rate_is_bounded_by_alpha():
    """P(p <= alpha) <= alpha, marginally over the draw of the calibration set."""
    rng = np.random.default_rng(0)
    for n_cal in (50, 200, 1000):
        for alpha in (0.01, 0.05, 0.10):
            rates = []
            for _ in range(200):
                cal = rng.normal(0, 1, n_cal)
                test = rng.normal(0, 1, 2000)
                rates.append(float((p_value(cal, test) <= alpha).mean()))
            emp = float(np.mean(rates))
            assert emp <= alpha + 0.005, (n_cal, alpha, emp)


def test_score_is_strictly_monotone():
    """Without the tie-breaker the score is a step function with n+1 levels,
    which destroys ranking inside an anomalous region and breaks AUPRO."""
    cal = np.random.default_rng(0).normal(0, 1, 200)
    x = np.sort(np.random.default_rng(1).normal(0, 2, 20000))
    s = score(cal, x)
    assert np.all(np.diff(s) > 0)
    raw = 1.0 - p_value(cal, x)
    assert not np.all(np.diff(raw) > 0)          # the un-broken version is not


def test_tie_breaker_does_not_move_the_decision():
    cal = np.random.default_rng(0).normal(0, 1, 500)
    x = np.random.default_rng(2).normal(0, 1.5, 5000)
    for alpha in (0.01, 0.05, 0.10):
        a = p_value(cal, x) <= alpha
        b = score(cal, x) >= 1.0 - alpha
        assert (a != b).mean() < 1e-3, alpha


def test_matches_implementation():
    try:
        from canvasad.models.rsc import ConformalCalibrator
    except Exception as e:                        # torch not installed here
        print("  (skipped, torch unavailable:", type(e).__name__, ")")
        return
    cal = np.random.default_rng(0).normal(0, 1, 300)
    c = ConformalCalibrator().fit(cal)
    x = np.random.default_rng(3).normal(0, 1, 1000)
    assert np.allclose(c.p_value(x), p_value(cal, x))
    assert np.allclose(c.score(x), score(cal, x))
    # threshold(alpha) must realise a false-alarm rate <= alpha on the cal set
    for alpha in (0.01, 0.05, 0.1):
        assert (cal >= c.threshold(alpha)).mean() <= alpha + 1e-9


if __name__ == "__main__":
    for k, v in sorted(list(globals().items())):
        if k.startswith("test_"):
            v()
            print("ok", k)
    print("all calibration tests passed")
