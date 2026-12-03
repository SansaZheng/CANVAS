"""Project a canvas-grid score map back onto a sample's native GT granularity.

Component 1 renders every modality onto the same square canvas, so every model
in this repo produces the same (G, G) map regardless of what went in.  The
ground truth, however, keeps its own granularity: pixels for images, *frames*
for video, *steps* for a time series.  This function is the inverse of the
renderer's `locators`, and it is shared by CANVAS and by every baseline so that
a video score is turned into frame scores the same way for all of them.
"""
from __future__ import annotations

from typing import Any

import numpy as np


def project(map_g: np.ndarray, sample: Any) -> np.ndarray:
    """(G, G) canvas map -> pixel map / per-frame vector / per-step vector."""
    import torch
    import torch.nn.functional as F

    loc = (sample.meta.get("locators") or [{}])[0]
    kind = loc.get("kind", "pixel")
    arr = np.asarray(map_g, dtype=np.float32)
    m = torch.from_numpy(arr)[None, None]

    if kind == "pixel":
        h, w = loc.get("orig_hw", arr.shape[:2])
        return F.interpolate(m, size=(int(h), int(w)), mode="bilinear",
                             align_corners=False)[0, 0].numpy()

    if kind == "temporal":
        # time runs along x in these panels, so a column max is the per-step score
        n = int(loc.get("n_steps", arr.shape[1]))
        col = torch.from_numpy(arr).max(0).values[None, None]
        return F.interpolate(col, size=n, mode="linear", align_corners=False)[0, 0].numpy()

    if kind == "grid":
        # panel 1 is a g x g mosaic of keyframes; cell j scores frame_index[j],
        # and the frames in between are linearly interpolated
        g = int(loc.get("grid", 3))
        idx = list(loc.get("frame_index", range(g * g)))
        b = np.linspace(0, arr.shape[0], g + 1).astype(int)
        cell = np.array([[arr[b[r]:b[r + 1], b[c]:b[c + 1]].max() for c in range(g)]
                         for r in range(g)]).ravel()
        # `frame_index` is clip-relative: the renderer only ever sees the frames
        # of this clip, so it indexes 0..T'-1, not the absolute video timeline.
        n = int(sample.meta.get("end", 0)) - int(sample.meta.get("start", 0))
        if n <= 0:
            n = int(max(idx) + 1) if idx else len(cell)
        local = np.asarray(idx, dtype=float)
        order = np.argsort(local)
        return np.interp(np.arange(n), local[order], cell[order])

    return arr
