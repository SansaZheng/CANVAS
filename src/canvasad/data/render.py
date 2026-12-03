"""Visual Abstraction — turn any modality into a small stack of RGB canvases.

This is the part of CANVAS that makes one model applicable to five very
different benchmarks.  A frozen ViT and an MLLM are both *image* readers; rather
than bolting a bespoke encoder onto every modality, we render each modality into
views that preserve the evidence a human inspector would look at:

    image        -> the photo itself                                    (1 view)
    rgb3d        -> photo | depth heatmap | surface-normal map          (3 views)
    video        -> keyframe grid | motion-energy map | difference strip(3 views)
    timeseries   -> global line plot | window plot | recurrence matrix  (3 views)

Every renderer also emits a `view_desc` string so the MLLM knows what each panel
is, and per-view `locator` metadata so a patch-level score on the canvas can be
mapped back to the native ground-truth granularity (pixel / frame / step).

Deliberately numpy-only (plus Pillow for resampling): rendering happens in the
dataloader workers, and matplotlib in that hot path is ~50x slower than the
rasteriser below.
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image

from ..registry import RENDERERS

# ---------------------------------------------------------------------------
# small colour-map LUT (viridis control points, linearly interpolated)
# ---------------------------------------------------------------------------
BG = (16, 18, 24)

_VIRIDIS = np.array(
    [
        [68, 1, 84], [72, 40, 120], [62, 74, 137], [49, 104, 142],
        [38, 130, 142], [31, 158, 137], [53, 183, 121], [109, 205, 89],
        [180, 222, 44], [253, 231, 37],
    ],
    dtype=np.float32,
)


def colorize(x: np.ndarray, lo: Optional[float] = None, hi: Optional[float] = None) -> np.ndarray:
    """(H, W) float -> (H, W, 3) uint8 using the viridis LUT."""
    x = np.asarray(x, dtype=np.float32)
    lo = float(np.nanmin(x)) if lo is None else lo
    hi = float(np.nanmax(x)) if hi is None else hi
    if not np.isfinite(lo) or not np.isfinite(hi) or hi - lo < 1e-12:
        return np.zeros(x.shape + (3,), dtype=np.uint8)
    t = np.clip((np.nan_to_num(x, nan=lo) - lo) / (hi - lo), 0.0, 1.0) * (len(_VIRIDIS) - 1)
    i0 = np.floor(t).astype(np.int32)
    i1 = np.minimum(i0 + 1, len(_VIRIDIS) - 1)
    w = (t - i0)[..., None]
    out = _VIRIDIS[i0] * (1 - w) + _VIRIDIS[i1] * w
    return out.astype(np.uint8)


def resize(img: np.ndarray, size: int) -> np.ndarray:
    """Square-resize an (H, W, 3) uint8 image with bilinear resampling."""
    if img.shape[0] == size and img.shape[1] == size:
        return img
    return np.asarray(Image.fromarray(img).resize((size, size), Image.BILINEAR))


# ---------------------------------------------------------------------------
# fast pure-numpy line rasteriser (no matplotlib in the dataloader)
# ---------------------------------------------------------------------------
def rasterize_series(
    values: np.ndarray,
    height: int,
    width: int,
    *,
    lo: Optional[float] = None,
    hi: Optional[float] = None,
    line: Sequence[int] = (250, 250, 250),
    bg: Sequence[int] = (16, 18, 24),
    grid: bool = True,
) -> np.ndarray:
    """Draw a 1-D signal as a connected line plot, vectorised over columns.

    Each output column covers `len(values) / width` samples; we fill the full
    [min, max] span of that bucket so short spikes survive downsampling — which
    matters, because a one-step spike is exactly the anomaly we are hunting.
    """
    v = np.asarray(values, dtype=np.float32).ravel()
    canvas = np.tile(np.asarray(bg, dtype=np.uint8), (height, width, 1))
    if v.size == 0:
        return canvas
    lo = float(np.nanmin(v)) if lo is None else lo
    hi = float(np.nanmax(v)) if hi is None else hi
    if hi - lo < 1e-12:
        hi = lo + 1.0

    if grid:
        canvas[:: max(height // 4, 1), :] = np.asarray(bg, dtype=np.uint8) + 18
        canvas[:, :: max(width // 8, 1)] = np.asarray(bg, dtype=np.uint8) + 18

    y = (1.0 - (np.nan_to_num(v, nan=lo) - lo) / (hi - lo)) * (height - 1)
    y = np.clip(y, 0, height - 1)

    if v.size <= width:
        # fewer samples than columns: interpolate so the line spans the panel
        ymin = np.interp(np.linspace(0, v.size - 1, width), np.arange(v.size), y).astype(np.float32)
        ymax = ymin.copy()
    else:
        # column c covers samples [edges[c], edges[c + 1]); keep the full
        # [min, max] span so a single-step spike survives down-sampling — that
        # spike is precisely the anomaly we are hunting.
        edges = np.linspace(0, v.size, width + 1).astype(np.int64)
        edges[1:] = np.maximum(edges[1:], edges[:-1] + 1)
        starts = np.minimum(edges[:-1], v.size - 1)
        ymin = np.minimum.reduceat(y, starts).astype(np.float32)
        ymax = np.maximum.reduceat(y, starts).astype(np.float32)

    # connect adjacent columns so the line stays continuous
    prev = np.concatenate([ymin[:1], ymax[:-1]])
    ymin = np.fmin(ymin, prev)
    ymax = np.fmax(ymax, prev)

    rows = np.arange(height, dtype=np.float32)[:, None]
    hit = (rows >= ymin[None, :] - 0.5) & (rows <= ymax[None, :] + 0.5)
    canvas[hit] = np.asarray(line, dtype=np.uint8)
    return canvas


def recurrence_matrix(values: np.ndarray, size: int) -> np.ndarray:
    """Down-sampled self-distance matrix: periodicity breaks show as bright
    off-diagonal blocks, which a ViT reads far more easily than a raw trace."""
    v = np.asarray(values, dtype=np.float32)
    if v.ndim == 1:
        v = v[:, None]
    t = v.shape[0]
    if t == 0:
        return np.zeros((size, size), dtype=np.float32)
    idx = np.linspace(0, t - 1, min(size, t)).astype(np.int64)
    s = v[idx]
    s = (s - s.mean(0, keepdims=True)) / (s.std(0, keepdims=True) + 1e-6)
    d = np.linalg.norm(s[:, None, :] - s[None, :, :], axis=-1)
    if d.shape[0] != size:
        d = np.asarray(
            Image.fromarray(d.astype(np.float32), mode="F").resize((size, size), Image.BILINEAR)
        )
    return d


def surface_normals(depth: np.ndarray) -> np.ndarray:
    """Depth -> RGB-encoded surface normals.  Dents and bulges that are nearly
    invisible in a depth heatmap pop out here, which is why MVTec 3D-AD methods
    almost always consume normals rather than raw depth."""
    d = np.nan_to_num(np.asarray(depth, dtype=np.float32))
    gy, gx = np.gradient(d)
    n = np.stack([-gx, -gy, np.ones_like(d)], axis=-1)
    n /= np.linalg.norm(n, axis=-1, keepdims=True) + 1e-8
    return ((n * 0.5 + 0.5) * 255).astype(np.uint8)


# ---------------------------------------------------------------------------
# renderers
# ---------------------------------------------------------------------------
class BaseRenderer:
    """Returns (canvas, text_extras, locators)."""

    n_views: int = 1

    def __init__(self, size: int = 448) -> None:
        self.size = size

    def __call__(self, raw: Dict[str, np.ndarray]) -> Tuple[np.ndarray, Dict[str, Any], List[Dict[str, Any]]]:
        raise NotImplementedError

    @staticmethod
    def _stack(views: Sequence[np.ndarray]) -> np.ndarray:
        return np.stack([np.ascontiguousarray(v) for v in views], axis=0).astype(np.uint8)

    def _letterbox(self, panel: np.ndarray) -> np.ndarray:
        """Centre a wide/short panel inside a square canvas without stretching."""
        out = np.tile(np.array(BG, np.uint8), (self.size, self.size, 1))
        h = min(panel.shape[0], self.size)
        top = (self.size - h) // 2
        out[top:top + h] = panel[:h, : self.size]
        return out


@RENDERERS.register("image")
class ImageRenderer(BaseRenderer):
    n_views = 1

    def __call__(self, raw):
        img = resize(raw["rgb"], self.size)
        loc = [{"kind": "pixel", "orig_hw": tuple(raw["rgb"].shape[:2])}]
        return self._stack([img]), {"view_desc": "a single photograph of the object"}, loc


@RENDERERS.register("rgb3d")
class RGB3DRenderer(BaseRenderer):
    """MVTec 3D-AD style: the RGB photo carries texture defects, the depth /
    normal panels carry geometric ones.  Keeping them as separate panels (rather
    than early-fusing channels) lets the MoE router send each to a different
    expert, and lets the MLLM name *which* evidence it used."""

    n_views = 3

    def __call__(self, raw):
        rgb = resize(raw["rgb"], self.size)
        depth = np.nan_to_num(np.asarray(raw["depth"], dtype=np.float32))
        valid = depth > 0
        lo = float(np.percentile(depth[valid], 1)) if valid.any() else 0.0
        hi = float(np.percentile(depth[valid], 99)) if valid.any() else 1.0
        dmap = resize(colorize(depth, lo, hi), self.size)
        nmap = resize(surface_normals(depth), self.size)
        text = {
            "view_desc": "panel 1 = RGB photo, panel 2 = depth heat-map "
            "(purple near / yellow far), panel 3 = surface normals "
            "(colour changes mark slope changes: dents, bulges, cracks)"
        }
        loc = [{"kind": "pixel", "orig_hw": tuple(raw["rgb"].shape[:2])}] * 3
        return self._stack([rgb, dmap, nmap]), text, loc


@RENDERERS.register("video")
class VideoRenderer(BaseRenderer):
    """A clip becomes: an ordered keyframe grid (what happened), a motion-energy
    map (where it happened) and a per-frame difference strip (when it happened).
    The strip is the panel that carries frame-level localisation, so it is
    rendered at exactly `size` columns and read back column-wise."""

    n_views = 3

    def __init__(self, size: int = 448, grid: int = 3) -> None:
        super().__init__(size)
        self.grid = grid

    def __call__(self, raw):
        frames = np.asarray(raw["frames"])                      # (T, H, W, 3) uint8
        t = int(frames.shape[0])
        k = self.grid * self.grid
        idx = np.linspace(0, max(t - 1, 0), k).astype(np.int64)
        bounds = np.linspace(0, self.size, self.grid + 1).astype(np.int64)

        mosaic = np.tile(np.array(BG, np.uint8), (self.size, self.size, 1))
        for j, fi in enumerate(idx):
            r, c = divmod(j, self.grid)
            y0, y1, x0, x1 = bounds[r], bounds[r + 1], bounds[c], bounds[c + 1]
            tile = np.asarray(
                Image.fromarray(frames[fi]).resize((int(x1 - x0), int(y1 - y0)), Image.BILINEAR)
            )
            mosaic[y0:y1, x0:x1] = tile

        g = frames.astype(np.float32).mean(-1)                  # (T, H, W)
        diff = np.abs(np.diff(g, axis=0)) if t > 1 else np.zeros((1,) + g.shape[1:], np.float32)
        energy = resize(colorize(diff.max(0)), self.size)

        per_frame = diff.reshape(diff.shape[0], -1).mean(1)     # (T-1,)
        strip = self._letterbox(rasterize_series(per_frame, self.size // 3, self.size))

        text = {
            "view_desc": "panel 1 = {n} keyframes in reading order, panel 2 = peak "
            "motion energy over the clip, panel 3 = per-frame motion magnitude "
            "(left = clip start, right = clip end)".format(n=k)
        }
        loc = [
            {"kind": "grid", "frame_index": idx.tolist(), "grid": self.grid},
            {"kind": "pixel", "orig_hw": tuple(frames.shape[1:3])},
            {"kind": "temporal", "n_steps": int(t), "axis": "x"},
        ]
        return self._stack([mosaic, energy, strip]), text, loc


@RENDERERS.register("timeseries")
class TimeSeriesRenderer(BaseRenderer):
    """Casting a signal to an image is not a gimmick: on TSAD benchmarks,
    plot-then-look consistently beats feeding the same numbers to an LLM as text
    (VLM4TS, AAAI'26).  We give the model three complementary reads —

      * an overview plot of every channel (global context / trend break),
      * a per-channel heat strip, time on x (which channel misbehaves),
      * a recurrence matrix (periodicity break, regime change),

    and we keep the raw values in `raw` so the numeric expert head still sees
    them at full resolution.  Time maps to the x axis in panels 1 and 2, so a
    patch score is projected back onto steps by column.
    """

    n_views = 3

    def __call__(self, raw):
        v = np.asarray(raw["values"], dtype=np.float32)
        if v.ndim == 1:
            v = v[:, None]
        t, c = v.shape

        mu = v.mean(0, keepdims=True)
        sd = v.std(0, keepdims=True) + 1e-6
        z = (v - mu) / sd

        # panel 1: overlaid channels, one hue band each, shared y-scale
        overview = np.tile(np.array(BG, np.uint8), (self.size, self.size, 1))
        # full min/max, never a robust percentile: in anomaly detection the
        # outlier *is* the signal, so clipping it off the canvas would hide
        # exactly what the model must see.
        lo, hi = float(z.min()), float(z.max())
        n_draw = min(c, 8)
        for ci in range(n_draw):
            hue = tuple(int(x) for x in _VIRIDIS[int(ci / max(n_draw - 1, 1) * (len(_VIRIDIS) - 1))])
            layer = rasterize_series(z[:, ci], self.size, self.size, lo=lo, hi=hi,
                                     line=hue, grid=(ci == 0))
            if ci == 0:
                overview = layer                       # keeps the grid lines
            else:
                drawn = np.all(layer == np.array(hue, np.uint8), axis=-1)
                overview[drawn] = layer[drawn]

        # panel 2: channel x time heat strip
        strip = np.clip(np.abs(z), 0, 4).T                       # (C, T)
        heat = resize(colorize(strip, 0.0, 4.0), self.size)

        # panel 3: recurrence / self-distance
        rec = resize(colorize(recurrence_matrix(z, self.size)), self.size)

        text = {
            "view_desc": "panel 1 = all channels z-scored on a shared scale (x = time), "
            "panel 2 = |z| heat-map, rows = channels, x = time, "
            "panel 3 = self-distance matrix (bright off-diagonal blocks = regime change)",
            "stats": "T={t}, C={c}, per-channel mean {mu} / std {sd}".format(
                t=t, c=c,
                mu=np.round(mu.ravel()[:6], 3).tolist(),
                sd=np.round(sd.ravel()[:6], 3).tolist(),
            ),
        }
        loc = [
            {"kind": "temporal", "n_steps": t, "axis": "x"},
            {"kind": "temporal", "n_steps": t, "axis": "x", "channels": c},
            {"kind": "recurrence", "n_steps": t},
        ]
        return self._stack([overview, heat, rec]), text, loc


def build_renderer(modality: str, size: int = 448, **kwargs: Any) -> BaseRenderer:
    return RENDERERS.build(modality, size=size, **kwargs)
