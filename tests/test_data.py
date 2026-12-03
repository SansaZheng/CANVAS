"""Renderer, text-bank and split-protocol invariants (all torch-free)."""
from __future__ import annotations

import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))

from canvasad.data.base import ADSample, MODALITIES
from canvasad.data.render import build_renderer
from canvasad.data.textbank import (compositional_prompts, default_card,
                                    simple_prompts, text_bank)


def test_every_renderer_emits_a_valid_canvas():
    rng = np.random.default_rng(0)
    raws = {
        "image": {"rgb": rng.integers(0, 255, (128, 160, 3), dtype=np.uint8)},
        "rgb3d": {"rgb": rng.integers(0, 255, (128, 128, 3), dtype=np.uint8),
                  "depth": rng.random((128, 128)).astype(np.float32)},
        "video": {"frames": rng.integers(0, 255, (24, 64, 80, 3), dtype=np.uint8)},
        "timeseries": {"values": rng.normal(0, 1, (500, 5)).astype(np.float32)},
    }
    for mod in MODALITIES:
        r = build_renderer(mod, 224)
        canvas, extra, loc = r(raws[mod])
        assert canvas.dtype == np.uint8 and canvas.ndim == 4 and canvas.shape[-1] == 3
        assert canvas.shape[1] == canvas.shape[2] == 224
        assert canvas.shape[0] == r.n_views == len(loc)
        assert "view_desc" in extra
        s = ADSample(uid="u", modality=mod, dataset="d", category="c", canvas=canvas,
                     label=0, mask=None, meta={"locators": loc})
        s.validate()


def test_renderer_keeps_a_single_step_spike():
    """A one-step spike *is* the anomaly on a time series; a renderer that
    down-samples it away hides exactly what the model must see."""
    v = np.zeros((2000, 1), dtype=np.float32)
    v[977] = 40.0
    canvas, _, _ = build_renderer("timeseries", 224)({"values": v})
    flat = np.zeros((2000, 1), dtype=np.float32)
    canvas_flat, _, _ = build_renderer("timeseries", 224)({"values": flat})
    assert not np.array_equal(canvas[0], canvas_flat[0])


def test_sample_validation_rejects_inconsistent_labels():
    c = np.zeros((1, 8, 8, 3), np.uint8)
    ok = ADSample(uid="u", modality="image", dataset="d", category="c", canvas=c,
                  label=0, mask=np.zeros((8, 8), np.uint8))
    ok.validate()
    bad = ADSample(uid="u", modality="image", dataset="d", category="c", canvas=c,
                   label=0, mask=np.ones((8, 8), np.uint8))
    try:
        bad.validate()
    except ValueError:
        return
    raise AssertionError("a normal sample with a positive mask must be rejected")


def test_prompt_banks():
    assert len(compositional_prompts("screw", False)) == 70
    assert len(compositional_prompts("screw", True)) == 70
    assert set(compositional_prompts("screw", False)) & set(
        compositional_prompts("screw", True)) == set()
    assert len(simple_prompts("screw", False)) == 11


def test_text_bank_never_leaks_per_category_defects():
    """`anomaly_hints` must be the *same* generic vocabulary for every category
    of a dataset - a per-category defect list would leak test information into
    a zero-shot prompt."""
    for ds in ("mvtec_ad", "visa", "mpdd", "btad"):
        bank = text_bank(ds)
        assert bank, ds
        hints = {tuple(v["anomaly_hints"]) for v in bank.values()}
        assert len(hints) == 1, (ds, len(hints))
    card = default_card("mvtec_ad", "screw")
    assert "screw" in card["normal_desc"]


def test_default_card_for_unknown_category():
    c = default_card("real_iad", "audiojack")
    assert c["object"] == "audiojack" and c["normal_desc"] and c["anomaly_hints"]


if __name__ == "__main__":
    for k, v in sorted(list(globals().items())):
        if k.startswith("test_"):
            v()
            print("ok", k)
    print("all data tests passed")
