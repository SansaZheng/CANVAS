"""Give any baseline the same per-category conformal calibration CANVAS uses.

Reviewers of the pooled protocol asked the obvious control: calibrated CANVAS is
compared with *uncalibrated* baselines, so how much of the lead is the detector
and how much is the calibration step?  This wrapper answers it by measurement.
It leaves the wrapped method untouched, scores the held-out calibration normals
with it, and then reports ``1 - p`` through the very same
:class:`~canvasad.models.rsc.ConformalCalibrator` (same tie-breaker) that CANVAS
goes through.  The pre-calibration score is kept as ``score_raw``, so one run
yields both columns.
"""
from __future__ import annotations

from types import SimpleNamespace
from typing import Any, Dict, Sequence

import numpy as np

from ..models.rsc import ConformalCalibrator


class ConformalWrapped:
    """``method -> method + per-category split-conformal calibration``."""

    def __init__(self, inner: Any) -> None:
        self.inner = inner
        self.calibrators: Dict[str, ConformalCalibrator] = {}
        self.n_calib: Dict[str, int] = {}

    def __getattr__(self, name: str) -> Any:          # project(), key, paper, ...
        return getattr(self.inner, name)

    def fit_category(self, category: str, support: Sequence[np.ndarray],
                     card: Dict[str, Any], calib: Sequence[np.ndarray] = ()) -> None:
        self.inner.fit_category(category, support, card, calib)
        # Baselines read only .canvas / .category / .label / .uid from a sample.
        scores = [float(self.inner.predict(SimpleNamespace(
            canvas=c, category=category, label=0, uid="calib/%s/%d" % (category, i)))["score"])
            for i, c in enumerate(calib)]
        self.calibrators[category] = ConformalCalibrator().fit(scores)
        self.n_calib[category] = len(scores)

    def predict(self, sample: Any) -> Dict[str, Any]:
        out = dict(self.inner.predict(sample))
        raw = float(out["score"])
        out["score_raw"] = raw
        out["score"] = float(self.calibrators[sample.category].score(raw)[0])
        return out
