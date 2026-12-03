"""The evaluation-protocol invariants that a wrong number would hide behind."""
from __future__ import annotations

import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))

from canvasad.data.builder import support_and_calib


class _FakeDataset:
    """Minimal stand-in: a normal pool of identifiable strings and a renderer
    that just records which one it was asked for."""

    def __init__(self, n_pool: int) -> None:
        self._pool = ["good_{:04d}.png".format(i) for i in range(n_pool)]
        self.requested = []

    def normal_pool(self, category):
        return list(self._pool)

    def canvas_for_pool(self, ident):
        self.requested.append(ident)
        idx = int(ident.split("_")[1].split(".")[0])
        return np.full((1, 4, 4, 3), idx % 256, dtype=np.uint8)


def _ids(canvases):
    return [int(c[0, 0, 0, 0]) for c in canvases]


def test_support_and_calibration_are_disjoint():
    """RSC's conformal guarantee is void if the calibration images are the same
    images the memory was built from."""
    ds = _FakeDataset(200)
    sup, cal = support_and_calib(ds, "c", k_shot=4, n_calib=16, seed=0)
    assert len(sup) == 4 and len(cal) == 16
    assert not (set(_ids(sup)) & set(_ids(cal)))


def test_selection_is_deterministic_across_calls():
    """Every method in the table must receive the *same* support set, otherwise
    the comparison is partly a draw from the normal pool."""
    a = support_and_calib(_FakeDataset(200), "c", k_shot=4, n_calib=16, seed=0)
    b = support_and_calib(_FakeDataset(200), "c", k_shot=4, n_calib=16, seed=0)
    assert _ids(a[0]) == _ids(b[0]) and _ids(a[1]) == _ids(b[1])


def test_different_seeds_give_different_support():
    a = support_and_calib(_FakeDataset(200), "c", k_shot=4, n_calib=8, seed=0)
    b = support_and_calib(_FakeDataset(200), "c", k_shot=4, n_calib=8, seed=1)
    assert _ids(a[0]) != _ids(b[0])


def test_full_shot_uses_the_whole_pool():
    ds = _FakeDataset(37)
    sup, _ = support_and_calib(ds, "c", k_shot=-1, n_calib=0, seed=0)
    assert len(sup) == 37


def test_full_shot_holdout_matches_the_few_shot_calibration_set():
    """A calibrated full-shot baseline must calibrate on the SAME images the
    4-shot methods do, and must not keep them in its memory."""
    few_sup, few_cal = support_and_calib(_FakeDataset(200), "c", k_shot=4, n_calib=16, seed=0)
    sup, cal = support_and_calib(_FakeDataset(200), "c", k_shot=-1, n_calib=16, seed=0,
                                 holdout_k=4)
    assert _ids(cal) == _ids(few_cal)
    assert not (set(_ids(sup)) & set(_ids(cal)))
    assert len(sup) == 200 - 16 and set(_ids(few_sup)) <= set(_ids(sup))


def test_conformal_wrapper_keeps_ranking_and_raw_score():
    """Wrapping a baseline must not change its per-category ranking (Prop. 3),
    must expose the uncalibrated score, and must put normals on the p-value grid."""
    from types import SimpleNamespace
    from canvasad.baselines.conformal_wrap import ConformalWrapped
    from canvasad.metrics import roc_auc

    class _Inner:                      # score = mean pixel value, scaled per category
        def fit_category(self, category, support, card, calib=()):
            self.scale = {"a": 1.0, "b": 50.0}[category]
        def predict(self, sample):
            return {"score": float(sample.canvas.mean()) * self.scale, "map": None}

    rng = np.random.default_rng(0)
    w = ConformalWrapped(_Inner())
    for cat in ("a", "b"):
        calib = [np.full((1, 2, 2, 3), v) for v in rng.normal(0.0, 1.0, 16)]
        w.fit_category(cat, [], {}, calib)
        vals = np.concatenate([rng.normal(0.0, 1.0, 60), rng.normal(1.5, 1.0, 60)])
        y = np.array([0] * 60 + [1] * 60)
        outs = [w.predict(SimpleNamespace(canvas=np.full((1, 2, 2, 3), v), category=cat,
                                          label=int(l), uid="t")) for v, l in zip(vals, y)]
        raw = np.array([o["score_raw"] for o in outs]); cal = np.array([o["score"] for o in outs])
        assert abs(roc_auc(y, raw) - roc_auc(y, cal)) < 1e-12
        assert np.all((cal >= 0) & (cal < 1 + 1e-5)) and w.n_calib[cat] == 16


def test_tiny_pool_falls_back_without_crashing():
    """With a pool of 4 there is nothing left for calibration; the fallback
    reuses the support set rather than silently producing an empty calibrator."""
    ds = _FakeDataset(4)
    sup, cal = support_and_calib(ds, "c", k_shot=4, n_calib=16, seed=0)
    assert len(sup) == 4 and len(cal) == 4
    assert _ids(sup) == _ids(cal)


def test_empty_pool_returns_empty():
    class _Empty(_FakeDataset):
        def normal_pool(self, category):
            return []
    sup, cal = support_and_calib(_Empty(0), "c", k_shot=4)
    assert sup == [] and cal == []


def test_table_tolerates_annotated_cells():
    """A `*` marking a VisA-trained checkpoint used to crash the mean and leave
    the report silently stale at an older revision."""
    import os
    import sys as _sys
    _sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                     "..", "scripts"))
    from make_tables import table
    res = {"canvas_l": {"mvtec_ad": {"mean": {"I-AUROC": 96.4}},
                        "visa": {"mean": {"I-AUROC": 87.0}}},
           "aprilgan": {"mvtec_ad": {"mean": {"I-AUROC": 87.5}, "aux_train": "visa"},
                        "visa": {"mean": {"I-AUROC": 77.3}, "aux_train": "mvtec_ad"}}}
    out = table(res, "I-AUROC", ["mvtec_ad", "visa"], "md")
    assert "87.5*" in out and "82.4" in out, out


def test_projection_shapes():
    try:
        from canvasad.utils.project import project
    except Exception as e:
        print("  (skipped, torch unavailable:", type(e).__name__, ")")
        return

    class S:
        pass

    m = np.zeros((64, 64), np.float32)
    m[:21, :21] = 5.0
    s = S(); s.meta = {"locators": [{"kind": "grid",
                                     "frame_index": list(np.linspace(0, 15, 9).astype(int)),
                                     "grid": 3}], "start": 32, "end": 48}
    out = project(m, s)
    assert out.shape == (16,) and int(out.argmax()) == 0
    s2 = S(); s2.meta = {"locators": [{"kind": "pixel", "orig_hw": (240, 360)}]}
    assert project(m, s2).shape == (240, 360)
    s3 = S(); s3.meta = {"locators": [{"kind": "temporal", "n_steps": 100}]}
    assert project(m, s3).shape == (100,)


if __name__ == "__main__":
    for k, v in sorted(list(globals().items())):
        if k.startswith("test_"):
            v()
            print("ok", k)
    print("all protocol tests passed")


def test_inverted_score_guard_fires():
    """The guard that would have caught AdaCLIP and AnomalyCLIP."""
    import os
    import sys as _sys
    _sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
    from canvasad.engine.evaluate import _warn_if_inverted
    seen = []
    _warn_if_inverted("bottle", {"I-AUROC": 35.9, "P-AUROC": 85.9}, seen.append)
    assert seen and "inverted" in seen[0]
    seen.clear()
    _warn_if_inverted("bottle", {"I-AUROC": 96.4, "P-AUROC": 96.5}, seen.append)   # healthy
    _warn_if_inverted("bottle", {"I-AUROC": 40.0, "P-AUROC": 48.0}, seen.append)   # just weak
    assert not seen


def test_run_bench_records_its_config():
    """A result file must say what produced it. Inferring settings from argparse
    defaults is how a coreset value went unverified across a whole table."""
    import io, os, re
    here = os.path.dirname(os.path.abspath(__file__))
    src = io.open(os.path.join(here, "..", "scripts", "run_bench.py"),
                  encoding="utf-8").read()
    assert 'res["config"]' in src
    for key in ("k_shot", "n_calib", "coreset", "arch", "canvas_size"):
        assert '"%s":' % key in src, key
