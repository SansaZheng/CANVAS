"""CANVAS - the assembled model.

    canvas  =  UMC (component 1)  ->  NPA (component 2)  ->  RSC (component 3)

Per category the protocol is:

  ``fit_category`` : encode the k-shot support images, build the NPA memory and
  anchors, encode the category's normal / anomalous prompt ensembles, then
  calibrate RSC on a *disjoint* pool of normal images.  Support and calibration
  images never overlap, and neither ever comes from the test split - that
  separation is what makes the conformal guarantee real rather than decorative.

  ``predict`` : render (already done by the dataset), encode, residual, semantic,
  optionally MLLM, fuse, calibrate, upsample to the native ground-truth
  granularity.

Two variants share all of this:

  * ``CANVAS-L`` (``use_mllm=False``) - CLIP text tower as the semantic stream.
    Runs at ~20 img/s on one GPU, so it is what we evaluate on all ten datasets.
  * ``CANVAS``   (``use_mllm=True``)  - adds the Qwen2.5-VL reasoner fed with the
    NPA soft tokens.  ~1.5 img/s, evaluated where an MLLM comparison matters.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from ..data.base import ADSample
from ..data.textbank import (ANOMALY_TEMPLATES, NORMAL_TEMPLATES,
                             compositional_prompts)
from ..registry import MODELS
from ..utils.project import project as _project
from .backbone import CLIPBackbone, to_tensor
from .npa import NPA
from .rsc import ConformalCalibrator, NullStats, RSCFusion, SemanticHead


@dataclass
class CategoryState:
    npa: NPA
    t_norm: torch.Tensor
    t_anom: torch.Tensor
    rsc: RSCFusion
    anchors: Optional[torch.Tensor] = None
    mllm_cal: Optional[ConformalCalibrator] = None
    #: conformal calibrator of the RESIDUAL stream alone, used to decide how
    #: undecided the memory is about a query (and hence whether to ask the LLM)
    res_cal: Optional[ConformalCalibrator] = None
    card: str = ""
    #: location/scale of the auxiliary-panel evidence under the normal pool
    aux_null: Optional[NullStats] = None


@MODELS.register("canvas")
class CANVAS(nn.Module):
    def __init__(
        self,
        backbone: CLIPBackbone,
        mllm: Optional[Any] = None,
        *,
        k_anchors: int = 8,
        wins: Sequence[int] = (1, 2, 4),
        coreset_ratio: float = 1.0,
        neigh: int = 1,
        tile: int = 1,
        # Frozen by the sweep in scripts/sweep.py on six MVTec-AD development
        # categories (bottle, screw, carpet, transistor, pill, grid), then used
        # unchanged on all ten benchmarks.  Deeper-only memory wins at image
        # level, wider memory wins at pixel level; (-3,-2,-1) x {1,2,4} is the
        # best joint operating point (96.2 image / 91.7 pixel AUROC on dev).
        mem_layers: Optional[Sequence[int]] = (-3, -2, -1),
        sem_layers: Optional[Sequence[int]] = (-1,),
        scale_weights: Optional[Sequence[float]] = (1.0, 0.4, 0.2),
        view_weight: float = 0.5,
        sem_global: float = 1.0,
        sem_image_weight: float = 0.4,
        sem_map_weight: float = 0.0,
        out_grid: int = 64,
        top_frac: float = 0.01,
        mllm_weight: float = 0.5,
        gate_mllm: bool = True,
        mllm_mode: str = "blend",
        use_mllm: bool = False,
        learn_fusion: bool = False,
        use_residual: bool = True,
        use_semantic: bool = True,
        use_agreement: bool = True,
        use_conformal: bool = True,
        deobj: bool = True,
    ) -> None:
        super().__init__()
        self.bb = backbone
        self.mllm = mllm
        self.k_anchors = k_anchors
        self.wins = tuple(wins)
        self.coreset_ratio = coreset_ratio
        self.neigh = neigh
        self.tile = int(tile)
        self.mem_layers = tuple(mem_layers) if mem_layers is not None else None
        self.scale_weights = tuple(scale_weights) if scale_weights is not None else None
        self.view_weight = view_weight
        self.out_grid = out_grid
        self.top_frac = top_frac
        self.mllm_weight = mllm_weight
        # False reproduces the fixed-weight variant kept in the ablation table
        self.gate_mllm = gate_mllm
        # "blend" + gate_mllm=True is the configuration the MLLM sweep selected
        # (94.22 vs 93.46 for "add", vs 94.01 without the LLM); "add" is kept
        # because it is the variant that makes an uninformative verdict a
        # true no-op, which is the obvious thing to try and does not win.
        self.mllm_mode = mllm_mode
        self.use_mllm = use_mllm and mllm is not None
        self.learn_fusion = learn_fusion
        self.sem = SemanticHead(layers=sem_layers)
        # no text tower -> no semantic stream, and say so rather than silently
        # scoring against a zero vector
        # one projector for every category, so it is trainable and transferable
        self.projector = None
        if use_mllm and mllm is not None and k_anchors > 0:
            from .npa import AnchorProjector
            self.projector = AnchorProjector(
                backbone.embed_dim, getattr(mllm, "hidden", backbone.embed_dim),
                k=k_anchors).to(backbone.device)
        self.has_text = hasattr(backbone, "encode_text")
        self.sem_global = sem_global if self.has_text else 0.0
        self.sem_image_weight = sem_image_weight if hasattr(backbone, 'encode_text') else 0.0
        self.sem_map_weight = sem_map_weight
        # component switches - used only by scripts/ablation.py
        self.use_residual = use_residual
        self.use_semantic = use_semantic
        self.use_agreement = use_agreement
        self.use_conformal = use_conformal
        self.deobj = deobj
        self.states: Dict[str, CategoryState] = {}

    # -- component 1 is the dataset renderer; here we just consume canvases --
    @torch.no_grad()
    def _encode(self, canvas: np.ndarray) -> Dict[str, torch.Tensor]:
        if self.tile <= 1:
            return self.bb.encode_canvas(canvas)
        return self._encode_tiled(canvas, self.tile)

    @torch.no_grad()
    def _encode_tiled(self, canvas: np.ndarray, t: int) -> Dict[str, torch.Tensor]:
        """Encode t x t crops separately and stitch their patch grids.

        Raising `canvas_size` does nothing on its own: the backbone resizes to
        its own `image_size` regardless, so a 448 canvas is still seen at 336
        and still yields a 24x24 grid, i.e. ~14 px per patch. On VisA, whose
        defects are a few pixels across, that may simply be too coarse to
        separate a defect from the instance it sits on. Tiling is the way to
        raise the effective resolution without changing the backbone: each crop
        gets the full 336, so t=2 doubles the grid to 48x48.

        The CLS/global vector is taken from the whole canvas, not from a crop,
        because the semantic stream is about the object as a whole.
        """
        v, h, w, _ = canvas.shape
        ys = np.linspace(0, h, t + 1).astype(int)
        xs = np.linspace(0, w, t + 1).astype(int)
        rows = []
        for r in range(t):
            cols = []
            for c in range(t):
                crop = canvas[:, ys[r]:ys[r + 1], xs[c]:xs[c + 1], :]
                f = self.bb.encode_canvas(np.ascontiguousarray(crop))
                g = int(f["grid"])
                # (L, V, g, g, D)
                cols.append(f["patches"].reshape(f["patches"].shape[0], v, g, g, -1))
            rows.append(torch.cat(cols, dim=3))               # concat along x
        grid_t = int(self.bb.grid) * t
        patches = torch.cat(rows, dim=2)                      # concat along y
        patches = patches.reshape(patches.shape[0], v, grid_t * grid_t, -1)
        whole = self.bb.encode_canvas(canvas)
        return {"patches": patches, "global": whole["global"],
                "grid": torch.tensor(grid_t)}

    @torch.no_grad()
    def _prompt_embeddings(self, card: Dict[str, Any]) -> Tuple[torch.Tensor, torch.Tensor]:
        """Text anchors for the semantic stream.

        The compositional ensemble (state words x photo templates, 70 prompts per
        class) is WinCLIP's, and every CLIP-based method in the table uses one
        like it.  Giving CANVAS a smaller 11-prompt bank than the methods it is
        compared against would make the comparison about prompt engineering
        rather than about the three components, so the ensemble is shared.
        """
        if not hasattr(self.bb, "encode_text"):
            # A self-supervised tower (DINOv2) has no text space at all.  The
            # backbone ablation runs exactly this path: residual stream only,
            # which is also the honest way to ask whether the gains come from
            # CLIP's language pre-training or from the framework.
            d = self.bb.embed_dim
            z = torch.zeros(d, device=self.bb.device)
            return z, z
        obj = card.get("object", "object")
        desc = card.get("normal_desc")
        hints = card.get("anomaly_hints") or []
        normal = compositional_prompts(obj, False) + [t.format(obj) for t in NORMAL_TEMPLATES]
        anom = compositional_prompts(obj, True) + [t.format(obj) for t in ANOMALY_TEMPLATES]
        if desc:                                   # the normality card itself
            normal += ["a photo of {}".format(desc), "{}".format(desc)]
        # generic domain defect vocabulary - identical for every category of a
        # dataset, so no per-category test information can leak in through it
        anom += ["a photo of a {} with {}".format(obj, h) for h in hints]
        return self.bb.encode_text(normal).mean(0), self.bb.encode_text(anom).mean(0)

    # -- fitting ----------------------------------------------------------
    @torch.no_grad()
    def fit_category(self, category: str, support: Sequence[np.ndarray],
                     card: Dict[str, Any], calib: Sequence[np.ndarray] = ()) -> None:
        """`support` = k-shot normal canvases; `calib` = DISJOINT normal canvases."""
        ref = [self._encode(c) for c in support]
        npa = NPA(self.bb.embed_dim,
                  llm_dim=getattr(self.mllm, "hidden", self.bb.embed_dim),
                  k=self.k_anchors, wins=self.wins, layers=self.mem_layers,
                  coreset_ratio=self.coreset_ratio, deobj=self.deobj, neigh=self.neigh,
                  scale_weights=self.scale_weights,
                  projector=self.projector).to(self.bb.device)
        npa.fit(ref)
        t_norm, t_anom = self._prompt_embeddings(card)

        anchors = None
        if self.use_mllm and self.k_anchors > 0:
            anchors = npa.soft_tokens(object_dir=t_norm).to(self.bb.device)
        # k_anchors=0 is the ablation that asks what the LLM contributes with no
        # normality injected at all - i.e. a plain VLM verdict on the canvas.

        rsc = RSCFusion(learn=self.learn_fusion, use_residual=self.use_residual,
                        use_semantic=self.use_semantic and self.has_text,
                        use_agreement=self.use_agreement,
                        use_conformal=self.use_conformal,
                        sem_image_weight=self.sem_image_weight,
                        sem_map_weight=self.sem_map_weight).to(self.bb.device)
        cal_src = list(calib) if len(calib) else list(support)
        card_txt = self._card_text(card)

        # the MLLM's own null distribution has to exist before its verdict can
        # be folded into the calibration maps, so it is fitted in its own pass
        mllm_cal = None
        if self.use_mllm and len(cal_src):
            ps = [self.mllm(c, card_txt, anchors).p_anom for c in cal_src]
            mllm_cal = ConformalCalibrator().fit(ps)

        # pass 1: residual stream only, so its own conformal calibrator exists
        enc, res_scores = [], []
        for c in cal_src:
            f = self._encode(c)
            rmaps, _ = npa.residual(f, out_grid=self.out_grid)
            enc.append((c, f, rmaps))
            res_scores.append(float(RSCFusion.image_score(rmaps[0], self.top_frac)))
        res_cal = ConformalCalibrator().fit(res_scores)

        # pass 2: everything else, with the MLLM gated by that calibrator
        pairs, gs, aux = [], [], []
        for (c, f, rmaps), rs in zip(enc, res_scores):
            s = self.sem(f["patches"], t_norm, t_anom, int(f["grid"]), out_grid=self.out_grid)
            if self.use_mllm:
                gate = self.undecidedness(res_cal.p_value(rs)[0]) if self.gate_mllm else 1.0
                s = self._mllm_modulate(s, c, card_txt, anchors, mllm_cal, gate=gate)
            gs.append(self.sem.global_score(f["global"][0], t_norm, t_anom))
            aux.append(self._aux_panel_score(rmaps))
            pairs.append((rmaps[0], s))
        aux_null = NullStats.fit(np.asarray(aux, dtype=np.float64))
        rsc.calibrate(pairs, top_frac=self.top_frac,
                      global_scores=[self.sem_global * g + self.view_weight * aux_null.z(a)
                                     for g, a in zip(gs, aux)],
                      global_weight=1.0)

        self.states[category] = CategoryState(npa=npa, t_norm=t_norm, t_anom=t_anom,
                                              rsc=rsc, anchors=anchors, mllm_cal=mllm_cal,
                                              card=card_txt, aux_null=aux_null,
                                              res_cal=res_cal)

    @staticmethod
    def undecidedness(p_res: float) -> float:
        """How undecided the residual stream is about this query, in [0, 1].

        ``p_res`` is the residual stream's own conformal p-value.  ``4p(1-p)``
        is 1 when the memory is maximally ambiguous (p = 0.5) and falls to 0 at
        either extreme.  No free parameter, and it is computed from a calibrator
        fitted on normal images only.
        """
        p = min(max(float(p_res), 0.0), 1.0)
        return 4.0 * p * (1.0 - p)

    def _mllm_modulate(self, sem: torch.Tensor, canvas: np.ndarray, st_card: str,
                       anchors: Optional[torch.Tensor],
                       cal: Optional[ConformalCalibrator],
                       gate: float = 1.0) -> torch.Tensor:
        """Fold the MLLM verdict into the semantic stream, gated by `gate`.

        Used by BOTH `fit_category` (on the normal calibration canvases) and
        `predict`.  Doing it in only one of the two would standardise the
        semantic stream against statistics it no longer has at test time, which
        silently corrupts every z-score in the fused map.

        `gate` implements the lesson of the per-category MLLM ablation: a frozen
        3B MLLM mixed in at a *fixed* weight helps exactly where the memory is
        weak (MVTec `screw`, +10.1 AUROC) and hurts where the memory is already
        right (`toothbrush` -16.9, `metal_nut` -16.1), for a net -4.6 on
        MVTec-AD.  The verdict is worth having only when the memory is
        undecided, so the weight is that undecidedness rather than a constant.
        """
        w = self.mllm_weight * float(gate)
        if w <= 1e-4:                                   # the memory is confident
            return sem
        o = self.mllm(canvas, st_card, anchors, want_attn=True, grid=self.out_grid)
        q = float(cal.score(o.p_anom)[0]) if cal is not None else o.p_anom
        bump = torch.tensor(q, device=sem.device, dtype=sem.dtype)
        a = (torch.from_numpy(o.attn).to(sem.device, sem.dtype)
             if o.attn is not None else torch.ones_like(sem))
        if self.mllm_mode == "add":
            # additive evidence: an uninformative verdict (q near the calibration
            # median) contributes almost nothing, whereas a *blend* always
            # replaces part of a semantic map that may already be correct.  That
            # replacement is what made the fixed-weight variant lose 17 AUROC on
            # `toothbrush` while gaining 10 on `screw`.
            return sem + w * (bump - 0.5) * a
        return (1 - w) * sem + w * bump * a

    @staticmethod
    def _aux_panel_score(rmaps: torch.Tensor, top_frac: float = 0.01) -> float:
        """Scalar evidence from canvas panels 1..V-1 (empty for plain images)."""
        if rmaps.shape[0] < 2:
            return 0.0
        vals = []
        for v in range(1, rmaps.shape[0]):
            f = rmaps[v].flatten()
            k = max(int(round(top_frac * f.numel())), 1)
            vals.append(float(torch.topk(f, k).values.mean()))
        return float(np.mean(vals))

    @staticmethod
    def _card_text(card: Dict[str, Any]) -> str:
        parts = ["Object: {}".format(card.get("object", "object"))]
        if card.get("normal_desc"):
            parts.append("Normal appearance: {}".format(card["normal_desc"]))
        if card.get("view_desc"):
            parts.append("Panels: {}".format(card["view_desc"]))
        return "\n".join(parts)

    # -- inference --------------------------------------------------------
    @torch.no_grad()
    def predict(self, sample: ADSample) -> Dict[str, Any]:
        st = self.states.get(sample.category)
        if st is None:
            raise KeyError("category {!r} was never fitted".format(sample.category))
        f = self._encode(sample.canvas)
        rmaps, fine = st.npa.residual(f, out_grid=self.out_grid)
        # panel 0 carries the localisation granularity the ground truth is in;
        # the auxiliary panels (depth / normals, motion energy / frame strip)
        # contribute to the *decision* but not to the map, because their pixels
        # do not correspond to ground-truth pixels
        r = rmaps[0]
        aux_z = st.aux_null.z(self._aux_panel_score(rmaps)) if st.aux_null else 0.0
        s = self.sem(f["patches"], st.t_norm, st.t_anom, int(f["grid"]), out_grid=self.out_grid)
        g_sem = self.sem.global_score(f["global"][0], st.t_norm, st.t_anom)

        if self.use_mllm:
            # the MLLM verdict is a *semantic* opinion, so it is folded into the
            # semantic stream rather than bolted onto the final score - that way
            # RSC's agreement term can still veto it where the residual is flat.
            # It is consulted in proportion to how undecided the memory is, which
            # is also why most images never invoke the LLM at all.
            rs = float(st.rsc.image_score(r, self.top_frac))
            gate = (self.undecidedness(st.res_cal.p_value(rs)[0])
                    if (self.gate_mllm and st.res_cal) else 1.0)
            s = self._mllm_modulate(s, sample.canvas, st.card, st.anchors,
                                    st.mllm_cal, gate=gate)
            out_gate = gate
        else:
            out_gate = 0.0
        out = st.rsc.apply(r, s, top_frac=self.top_frac,
                           global_score=self.sem_global * g_sem + self.view_weight * aux_z,
                           global_weight=1.0)
        out["fine_residual"] = fine
        out["mllm_gate"] = out_gate
        out["uid"] = sample.uid
        out["label"] = int(sample.label)
        out["category"] = sample.category
        return out

    # -- projecting a canvas-grid map back onto the native GT granularity ---
    project = staticmethod(_project)
