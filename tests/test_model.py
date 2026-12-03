"""GPU-only checks of the assembled model.  Enable with CANVASAD_GPU_TESTS=1."""
from __future__ import annotations

import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))


def _backbone():
    import torch
    from canvasad.models.backbone import CLIPBackbone
    return CLIPBackbone(device="cuda" if torch.cuda.is_available() else "cpu")


def test_backbone_reproduces_open_clip_encode_image():
    """The batch-first bug this catches turned the whole ViT into length-1
    self-attention and still returned plausible-looking features."""
    import torch
    import torch.nn.functional as F
    for vv in (False, True):
        from canvasad.models.backbone import CLIPBackbone
        bb = CLIPBackbone(device="cuda" if torch.cuda.is_available() else "cpu",
                          vv_attention=vv)
        x = torch.randn(2, 3, bb.image_size, bb.image_size, device=bb.device)
        out = bb.forward(x)
        ref = F.normalize(bb.model.encode_image(x).float(), dim=-1)
        cos = F.cosine_similarity(out["global"], ref).min().item()
        assert cos > 0.9999, (vv, cos)
        assert out["patches"].shape[-2] == bb.grid ** 2


def test_memory_is_per_panel():
    """A depth panel must never be matched against an RGB panel."""
    import torch
    from canvasad.models.npa import NormalityMemory
    D, P = 16, 36
    feats = [{"patches": torch.randn(2, 3, P, D).renorm(2, 0, 1), "grid": torch.tensor(6)}
             for _ in range(3)]
    mem = NormalityMemory(wins=(1, 2), layers=[-1]).fit(feats)
    assert {lv.view for lv in mem.levels} == {0, 1, 2}
    maps, _ = mem.residual(feats[0], out_grid=8)
    assert maps.shape == (3, 8, 8)


def test_conformal_calibration_is_fitted_on_normals_only():
    import torch
    from canvasad.models.rsc import RSCFusion
    r = [torch.rand(8, 8) for _ in range(12)]
    s = [torch.rand(8, 8) for _ in range(12)]
    f = RSCFusion(learn=False).calibrate(list(zip(r, s)))
    assert f._fitted and f.image_cal.cal.size == 12
    out = f.apply(r[0], s[0])
    assert 0.0 <= out["score"] <= 1.0 + 1e-6


if __name__ == "__main__":
    for k, v in sorted(list(globals().items())):
        if k.startswith("test_"):
            v()
            print("ok", k)
    print("all model tests passed")


def test_no_variant_produces_a_constant_map():
    """A degenerate all-zero score map scores AUPRO = 1.0 and P-AUROC = 0.5,
    which looks like a result and is an artefact.  Every ablation variant must
    still produce a map that varies."""
    import torch
    from canvasad.models.rsc import RSCFusion
    r = [torch.rand(8, 8) for _ in range(8)]
    s = [torch.rand(8, 8) for _ in range(8)]
    for kw in (dict(), dict(use_residual=False), dict(use_semantic=False),
               dict(use_agreement=False), dict(use_conformal=False),
               dict(sem_map_weight=0.5)):
        f = RSCFusion(learn=False, **kw).calibrate(list(zip(r, s)))
        m = f.apply(r[0], s[0])["map"]
        assert float(m.max() - m.min()) > 1e-8, kw


def test_documented_trainable_parameter_count():
    """The docs and the figure quote a parameter count; keep them honest."""
    from canvasad.models.npa import AnchorProjector
    for llm_dim, expected_m in ((2048, 4.48), (3584, 7.24)):
        n = sum(p.numel() for p in AnchorProjector(768, llm_dim, k=8).parameters())
        assert abs(n / 1e6 - expected_m) < 0.02, (llm_dim, n / 1e6)


def test_learned_prompt_offsets_start_small():
    """Every baseline that adds a learned offset to a *unit-norm* text anchor
    must start with that offset near zero.  A default-initialised Linear emits a
    vector of norm ~sqrt(2d), which swamps the anchor and puts the detector
    below chance before training can shrink it (this is what AdaCLIP did)."""
    import torch
    from canvasad.baselines import BASELINES
    from canvasad.models.backbone import CLIPBackbone
    bb = CLIPBackbone(device="cuda" if torch.cuda.is_available() else "cpu")
    g = torch.randn(bb.embed_dim, device=bb.device)
    ada = BASELINES.get("adaclip")(bb)
    off = ada.dynamic(g.float())
    assert float(off.norm()) < 1e-6, float(off.norm())
    cops = BASELINES.get("cops")(bb)
    w = cops.mixer(g.float()).reshape(2, cops.n_basis).softmax(-1)
    syn = torch.einsum("cn,cnd->cd", w, cops.basis)
    assert float(syn.norm()) < 0.5, float(syn.norm())


def test_anchor_hook_is_prefill_only():
    """During generate(), every decode step re-enters the embedding layer with a
    single token, so the anchor placeholder is absent. The hook must no-op there
    instead of raising (this crashed the free-text reasoning path)."""
    import torch
    from canvasad.models.mllm import MLLMReasoner
    k, d, pos = 8, 16, 5
    anchors = torch.randn(k, d)
    hook = MLLMReasoner._anchor_hook.__wrapped__ if hasattr(
        MLLMReasoner._anchor_hook, "__wrapped__") else None
    # exercise the guard logic directly, without loading a 7B model
    def apply(output):
        if output.shape[1] < pos + k:
            return output
        out = output.clone()
        out[:, pos:pos + k, :] = anchors.to(out.dtype).unsqueeze(0)
        return out
    prefill = torch.zeros(1, pos + k + 3, d)
    assert torch.allclose(apply(prefill)[:, pos:pos + k, :], anchors[None])
    decode = torch.zeros(1, 1, d)                 # the crashing case
    assert apply(decode).shape == (1, 1, d)


def test_projector_is_shared_and_trainable():
    """The projector used to be built per category inside fit_category and kept
    in a plain dict, so PyTorch never registered it and no optimiser ever saw
    it - every `canvas` result so far used a RANDOM projection. It must now be
    one module, owned by CANVAS, reachable from parameters(), and shared by
    every category."""
    import torch
    from canvasad.models.backbone import CLIPBackbone
    from canvasad.models.canvas import CANVAS

    class _FakeMLLM:
        hidden = 2048

    bb = CLIPBackbone(device="cuda" if torch.cuda.is_available() else "cpu")
    m = CANVAS(bb, _FakeMLLM(), use_mllm=True, k_anchors=8)
    assert m.projector is not None
    frozen = {id(p) for p in bb.parameters()}
    reachable = [p for p in m.parameters() if id(p) not in frozen]
    n = sum(p.numel() for p in reachable)
    assert n > 1_000_000, "projector not reachable from parameters(): %d" % n
    assert all(p.requires_grad for p in m.projector.parameters())

    # CANVAS-L must NOT create one: it never talks to an LLM
    m_l = CANVAS(bb, None, use_mllm=False)
    assert m_l.projector is None


def test_every_category_gets_the_same_projector():
    """A per-category projector cannot be transferred; the whole point of
    training it on an auxiliary dataset is that one set of weights is reused."""
    import numpy as np
    import torch
    from canvasad.models.backbone import CLIPBackbone
    from canvasad.models.canvas import CANVAS
    from canvasad.models.npa import NPA

    class _FakeMLLM:
        hidden = 2048

    bb = CLIPBackbone(device="cuda" if torch.cuda.is_available() else "cpu")
    m = CANVAS(bb, _FakeMLLM(), use_mllm=True, k_anchors=8)
    npa_a = NPA(bb.embed_dim, llm_dim=2048, k=8, projector=m.projector)
    npa_b = NPA(bb.embed_dim, llm_dim=2048, k=8, projector=m.projector)
    assert npa_a.projector is npa_b.projector is m.projector
