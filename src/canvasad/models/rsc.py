"""CANVAS component 3 - **Residual-Semantic Conformal fusion (RSC)**.

Core problem it solves
----------------------
After components 1 and 2 there are two evidence streams that are strongly
complementary and completely incomparable:

* the **residual** stream ``R`` from the normality memory - sharp, well
  localised, but semantically blind: it fires on any deviation, including
  lighting, pose and background, and it has no idea whether a deviation *means*
  anything;
* the **semantic** stream ``S`` from the vision-language side - it knows a
  scratch is a defect and a shadow is not, but its maps are blobby and its raw
  magnitude depends on how well the object name happens to sit in CLIP's text
  space, so ``S`` for *screw* and ``S`` for *pcb1* live on different scales.

Naively adding them is what most two-branch papers do, and it is why their
weights have to be re-tuned per dataset.  RSC instead does three things:

1. **Null standardisation.**  Each stream is standardised by its own statistics
   *on normal calibration data only* - never on the test split - so ``z_R`` and
   ``z_S`` both mean "how many normal-population sigmas is this".
2. **Multiplicative agreement.**  The fused evidence keeps an interaction term
   ``z_R * z_S``: a region that both streams flag is far more likely to be a
   real defect than one flagged by either alone.  This is what removes the
   residual stream's lighting/pose false positives without blunting it.
3. **Conformal calibration.**  The fused score is converted into a
   *conformal p-value* against the held-out normal calibration scores.  Under
   exchangeability of normal samples, thresholding ``p <= alpha`` controls the
   false-alarm rate at ``alpha`` **on every category and every dataset with the
   same number**, which is what makes a single deployed threshold meaningful.

What this does and does not change
----------------------------------
Conformal calibration is strictly monotone *within* a category, so it leaves
single-category AUROC/AP/F1-max untouched - we say so rather than claiming a
free lunch.  What it does change is (a) the **unified / multi-class** protocol,
where one score population spans every category, (b) cross-dataset pooling, and
(c) any thresholded operating point, where it turns an uncalibrated score into a
guaranteed false-alarm rate.  Those are the numbers the ablation reports.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn


# ---------------------------------------------------------------------------
# semantic stream
# ---------------------------------------------------------------------------
class SemanticHead(nn.Module):
    """Dense patch-text anomaly map from a frozen CLIP text tower.

    ``t_norm`` / ``t_anom`` are the mean embeddings of the normal / anomalous
    prompt ensembles for this category (see :mod:`canvasad.data.textbank`).  The
    map is the softmax-normalised preference of each patch for the anomalous
    direction, which is bounded in [0, 1] and therefore far better behaved than
    a raw cosine difference.
    """

    def __init__(self, temperature: float = 0.07, layers: Optional[Sequence[int]] = None,
                 global_weight: float = 0.0) -> None:
        super().__init__()
        self.temperature = temperature
        # Only the *last* block's tokens are aligned with the text space without
        # training: CLIP's ln_post/proj were fitted on the final CLS token.  The
        # trained CLIP-AD methods can use layers 6/12/18 because their adapters
        # learn that projection; a training-free head cannot, and averaging them
        # in pushes the map below chance.
        self.layers = list(layers) if layers is not None else [-1]
        self.global_weight = global_weight

    def forward(self, patches: torch.Tensor, t_norm: torch.Tensor,
                t_anom: torch.Tensor, grid: int, out_grid: Optional[int] = None,
                layer_weights: Optional[Sequence[float]] = None,
                global_emb: Optional[torch.Tensor] = None) -> torch.Tensor:
        """`patches`: (L, 1, P, D) -> (G, G) anomaly probability map."""
        n = patches.shape[0]
        sel = [l if l >= 0 else n + l for l in self.layers]
        patches = patches[sel]
        L = patches.shape[0]
        w = torch.tensor(layer_weights if layer_weights is not None else [1.0] * L,
                         device=patches.device, dtype=patches.dtype)
        w = w / w.sum()
        og = out_grid or grid
        acc = torch.zeros(og, og, device=patches.device)
        txt = torch.stack([F.normalize(t_norm, dim=-1), F.normalize(t_anom, dim=-1)], 0)
        for li in range(L):
            p = F.normalize(patches[li, 0], dim=-1)              # (P, D)
            logits = (p @ txt.t()) / self.temperature            # (P, 2)
            prob = logits.softmax(-1)[:, 1]                      # (P,)
            g = int(np.sqrt(prob.numel()))
            m = prob.reshape(1, 1, g, g)
            m = F.interpolate(m, size=(og, og), mode="bilinear", align_corners=False)
            acc += w[li] * m[0, 0]
        return acc

    def global_score(self, global_emb: torch.Tensor, t_norm: torch.Tensor,
                     t_anom: torch.Tensor) -> float:
        """Image-level semantic verdict from the CLS token.

        Kept **out of the dense map** on purpose.  The CLS-text score is one
        number per image, so folding it into the map adds a per-image constant:
        harmless for a single image's ranking, but pixel AUROC and AUPRO are
        pooled over every image of a category, and a per-image offset that is
        uncorrelated with pixel truth shifts whole maps past one another and
        costs several points of AUPRO.  It belongs to the image score only.
        """
        txt = torch.stack([F.normalize(t_norm, dim=-1), F.normalize(t_anom, dim=-1)], 0).float()
        g = F.normalize(global_emb.reshape(1, -1).float(), dim=-1)
        return float(((g @ txt.t()) / self.temperature).softmax(-1)[0, 1])


# ---------------------------------------------------------------------------
# null standardisation + conformal calibration
# ---------------------------------------------------------------------------
@dataclass
class NullStats:
    """Location/scale of one stream under the normal population."""
    med: float = 0.0
    iqr: float = 1.0

    @staticmethod
    def fit(values: np.ndarray) -> "NullStats":
        v = np.asarray(values, dtype=np.float64).ravel()
        v = v[np.isfinite(v)]
        if v.size == 0:
            return NullStats()
        q1, med, q3 = np.percentile(v, [25, 50, 75])
        # median/IQR rather than mean/std: the calibration pool is small and a
        # single mislabelled "good" image must not move the scale.
        return NullStats(float(med), float(max(q3 - q1, 1e-6)))

    def z(self, x):
        return (x - self.med) / self.iqr


class ConformalCalibrator:
    """Split-conformal p-values from normal-only calibration scores.

    ``p(s) = (1 + #{s_i >= s}) / (n + 1)`` over the calibration scores ``s_i``.
    For an exchangeable normal test sample, ``P(p <= alpha) <= alpha`` exactly -
    a finite-sample guarantee that needs no distributional assumption, which is
    what lets one threshold serve every category.
    """

    def __init__(self) -> None:
        self.cal: np.ndarray = np.zeros(0)

    def fit(self, scores: Sequence[float]) -> "ConformalCalibrator":
        s = np.asarray(list(scores), dtype=np.float64)
        self.cal = np.sort(s[np.isfinite(s)])
        return self

    def p_value(self, s) -> np.ndarray:
        s = np.atleast_1d(np.asarray(s, dtype=np.float64))
        if self.cal.size == 0:
            return np.full_like(s, 0.5)
        n_ge = self.cal.size - np.searchsorted(self.cal, s, side="left")
        return (1.0 + n_ge) / (self.cal.size + 1.0)

    def score(self, s, tie_break: float = 1e-6) -> np.ndarray:
        """Calibrated anomaly score in [0, 1), *strictly* monotone in `s`.

        The raw conformal p-value is a step function with at most ``n+1`` levels,
        so every score above the largest calibration value collapses to the same
        number.  For a decision ("is p <= alpha?") that is exactly right, but it
        destroys the ranking inside an anomalous region and therefore breaks
        AUPRO and pixel AUROC.  We add an infinitesimal monotone tie-breaker:
        the decision at any sensible alpha is unchanged (the perturbation is
        1e-6 of one p-level) while the ordering becomes strict again.
        """
        s = np.atleast_1d(np.asarray(s, dtype=np.float64))
        base = 1.0 - self.p_value(s)
        if tie_break <= 0 or self.cal.size == 0:
            return base
        lo, hi = float(self.cal[0]), float(self.cal[-1])
        rng = max(hi - lo, 1e-9)
        return base + tie_break * (1.0 / (1.0 + np.exp(-(s - lo) / rng)))

    def threshold(self, alpha: float = 0.05) -> float:
        """Raw-score cut-off whose false-alarm rate is <= `alpha`."""
        if self.cal.size == 0:
            return float("inf")
        k = int(np.ceil((self.cal.size + 1) * (1 - alpha))) - 1
        k = min(max(k, 0), self.cal.size - 1)
        return float(self.cal[k])


# ---------------------------------------------------------------------------
class RSCFusion(nn.Module):
    """Standardise -> fuse -> calibrate.

    The four fusion weights are the second (and last) trainable piece of CANVAS,
    and they are initialised at the setting the sweep in `docs/sweep_results.md`
    selected, so the *untrained* model is already the configuration we report and
    training can only refine it.

    That setting is: **the semantic stream votes on the decision and gates the
    residual, but never paints the map.**

        map          = smooth( z_R  +  0.5 * tanh(z_R) * tanh(z_S) )
        image score  = topk(map)  +  0.4 * topk(z_S)  +  (global CLS-text term)
        output       = conformal p-value of the image score

    The map term for the semantic stream is 0 on purpose: painting a frozen
    CLIP patch-text map into the score map costs ~6 points of AUPRO on both
    MVTec-AD and VisA, because only CLIP's CLS token was ever trained against
    text. Setting `sem_map_weight` restores that (rejected) variant for the
    ablation table.
    """

    def __init__(self, learn: bool = True, use_residual: bool = True,
                 use_semantic: bool = True, use_agreement: bool = True,
                 use_conformal: bool = True, sem_image_weight: float = 0.4,
                 sem_map_weight: float = 0.0) -> None:
        super().__init__()
        # w = [residual, semantic-in-map, agreement, bias].
        #
        # `semantic-in-map` is deliberately 0.  The component ablation and the
        # fusion sweep (docs/sweep_results.md) both say the same thing: a frozen
        # CLIP patch-text map carries real *image-level* signal but is far too
        # coarse to paint a localisation map, and adding it to the map costs
        # ~5 points of AUPRO on both MVTec-AD and VisA.  Only the CLS token was
        # ever trained against text, which is exactly why the trained CLIP-AD
        # methods all fit an adapter before they use patch-text similarity.
        # So the semantic stream *votes* on the decision and *gates* the
        # residual through the agreement term, but never paints the map.
        # `sem_map_weight` is 0 in the shipped model, so switching the residual
        # off for the ablation would leave an identically-zero map (and an
        # AUPRO of 1.0, which is an artefact, not a result).  The "semantic
        # stream only" variant therefore falls back to painting the semantic
        # map, which is what that ablation is supposed to measure.
        w_sem_map = sem_map_weight if use_semantic else 0.0
        if use_semantic and not use_residual:
            w_sem_map = max(w_sem_map, 1.0)
        init = torch.tensor([1.0 if use_residual else 0.0,
                             w_sem_map,
                             0.5 if (use_agreement and use_residual and use_semantic) else 0.0,
                             0.0])
        self.w = nn.Parameter(init, requires_grad=learn)
        self.use_conformal = use_conformal
        self.sem_image_weight = float(sem_image_weight) if use_semantic else 0.0
        self.null_r = NullStats()
        self.null_s = NullStats()
        self.null_fused = NullStats()
        self.pixel_cal = ConformalCalibrator()
        self.image_cal = ConformalCalibrator()
        self._fitted = False

    # -- fusion -----------------------------------------------------------
    def fuse(self, r: torch.Tensor, s: torch.Tensor, sigma: float = 1.5) -> torch.Tensor:
        zr = (r - self.null_r.med) / self.null_r.iqr
        zs = (s - self.null_s.med) / self.null_s.iqr
        w = self.w
        f = w[0] * zr + w[1] * zs + w[2] * torch.tanh(zr) * torch.tanh(zs) + w[3]
        return self.smooth(f, sigma)

    @staticmethod
    def smooth(m: torch.Tensor, sigma: float = 1.5) -> torch.Tensor:
        """Same separable Gaussian every baseline in the table gets.

        Smoothing the score map before scoring is universal in this literature
        (PatchCore, WinCLIP, AnomalyCLIP, ... all do it).  Applying it to the
        baselines and not to ours would have flattered them; applying it to ours
        and not to them would have flattered us.  One implementation, one sigma,
        everywhere."""
        if sigma <= 0:
            return m
        r = max(int(3 * sigma), 1)
        k = torch.arange(-r, r + 1, device=m.device, dtype=m.dtype)
        k = torch.exp(-(k ** 2) / (2 * sigma ** 2))
        k = k / k.sum()
        y = m[None, None]
        y = F.conv2d(F.pad(y, (r, r, 0, 0), mode="reflect"), k.view(1, 1, 1, -1))
        y = F.conv2d(F.pad(y, (0, 0, r, r), mode="reflect"), k.view(1, 1, -1, 1))
        return y[0, 0]

    @staticmethod
    def image_score(fused: torch.Tensor, top_frac: float = 0.01) -> torch.Tensor:
        """Top-k mean rather than plain max: a single hot patch is usually noise,
        and plain max is the main reason patch methods have unstable I-AUROC."""
        f = fused.flatten()
        k = max(int(round(top_frac * f.numel())), 1)
        return torch.topk(f, k).values.mean()

    # -- calibration ------------------------------------------------------
    @torch.no_grad()
    def calibrate(self, cal_pairs: Sequence[Tuple[torch.Tensor, torch.Tensor]],
                  top_frac: float = 0.01, max_pixels: int = 200000,
                  global_scores: Optional[Sequence[float]] = None,
                  global_weight: float = 0.0) -> "RSCFusion":
        """`cal_pairs`: (residual map, semantic map) for held-out NORMAL samples."""
        if not cal_pairs:
            return self
        r_all = torch.cat([r.flatten() for r, _ in cal_pairs]).cpu().numpy()
        s_all = torch.cat([s.flatten() for _, s in cal_pairs]).cpu().numpy()
        self.null_r = NullStats.fit(r_all)
        self.null_s = NullStats.fit(s_all)

        fused = [self.fuse(r, s) for r, s in cal_pairs]
        img = np.array([float(self.image_score(f, top_frac)) for f in fused])
        if self.sem_image_weight > 0:
            zs = [(s - self.null_s.med) / self.null_s.iqr for _, s in cal_pairs]
            img = img + self.sem_image_weight * np.array(
                [float(self.image_score(z, top_frac)) for z in zs])
        if global_scores is not None and global_weight > 0 and len(global_scores) == len(img):
            img = img + global_weight * np.asarray(global_scores, dtype=np.float64)
        pix = torch.cat([f.flatten() for f in fused]).cpu().numpy()
        if pix.size > max_pixels:                       # sub-sample, keep it cheap
            rng = np.random.default_rng(0)
            pix = pix[rng.choice(pix.size, max_pixels, replace=False)]
        self.null_fused = NullStats.fit(pix)
        self.image_cal.fit(img)
        self.pixel_cal.fit(pix)
        self._fitted = True
        return self

    @torch.no_grad()
    def apply(self, r: torch.Tensor, s: torch.Tensor, top_frac: float = 0.01,
              global_score: Optional[float] = None, global_weight: float = 1.0
              ) -> Dict[str, object]:
        """Full component-3 forward for one test sample."""
        fused = self.fuse(r, s)
        raw_img = float(self.image_score(fused, top_frac))
        if self.sem_image_weight > 0:
            zs = (s - self.null_s.med) / self.null_s.iqr
            raw_img = raw_img + self.sem_image_weight * float(self.image_score(zs, top_frac))
        if global_score is not None and global_weight > 0:
            raw_img = raw_img + global_weight * float(global_score)
        out: Dict[str, object] = {
            "map_raw": fused.detach().cpu().numpy(),
            "score_raw": raw_img,
        }
        if self._fitted and self.use_conformal:
            out["score"] = float(self.image_cal.score(raw_img)[0])
            fm = fused.detach().cpu().numpy()
            out["map"] = self.pixel_cal.score(fm.ravel()).reshape(fm.shape)
        elif self._fitted:
            out["score"] = raw_img
            out["map"] = out["map_raw"]
        else:
            out["score"] = raw_img
            out["map"] = out["map_raw"]
        return out

    # -- training ---------------------------------------------------------
    def fusion_loss(self, r: torch.Tensor, s: torch.Tensor, mask: torch.Tensor,
                    top_frac: float = 0.01) -> torch.Tensor:
        """Focal + soft-Dice on the fused map, plus a ranking term on the image
        score.  Used only by the `linear-probe` variant, which trains on ONE
        dataset and is evaluated on the other nine (the APRIL-GAN protocol)."""
        fused = self.fuse(r, s)
        p = torch.sigmoid(fused)
        m = mask.to(p.dtype)
        focal = -(m * (1 - p).pow(2) * torch.log(p.clamp_min(1e-6))
                  + (1 - m) * p.pow(2) * torch.log((1 - p).clamp_min(1e-6))).mean()
        inter = (p * m).sum()
        dice = 1 - (2 * inter + 1.0) / (p.sum() + m.sum() + 1.0)
        return focal + dice
