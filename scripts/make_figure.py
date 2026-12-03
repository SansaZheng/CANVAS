#!/usr/bin/env python3
"""Render the CANVAS architecture figure (vector PDF + SVG + PNG).

Kept as code rather than a drawing file so the figure can be regenerated when
the method changes, and so the three components stay labelled with the exact
problem each one solves.
"""
from __future__ import annotations

import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.patheffects as pe
import numpy as np
from matplotlib import font_manager
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Polygon, Rectangle
import matplotlib.pyplot as plt

# ---------------------------------------------------------------- palette
INK      = "#16202e"
MUTED    = "#5d6b7d"
FAINT    = "#e7ecf2"
C1       = "#2f6fb2"   # component 1 - blue
C1_BG    = "#e8f1fa"
C2       = "#1f8a70"   # component 2 - green
C2_BG    = "#e6f4f0"
C3       = "#c2612f"   # component 3 - orange
C3_BG    = "#fbeee5"
GOLD     = "#b08422"
GREY_BG  = "#f5f7fa"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none",
})


def box(ax, x, y, w, h, fc, ec, lw=1.4, r=1.6, z=2, alpha=1.0, ls="-"):
    p = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size={}".format(r),
                       fc=fc, ec=ec, lw=lw, zorder=z, alpha=alpha, linestyle=ls)
    ax.add_patch(p)
    return p


def txt(ax, x, y, s, size=9, color=INK, weight="normal", ha="center", va="center",
        z=5, style="normal", family=None):
    return ax.text(x, y, s, fontsize=size, color=color, fontweight=weight,
                   ha=ha, va=va, zorder=z, fontstyle=style,
                   family=family or "DejaVu Sans")


def arrow(ax, p0, p1, color=MUTED, lw=1.5, z=3, rad=0.0, style="-|>", ms=9, ls="-"):
    a = FancyArrowPatch(p0, p1, arrowstyle=style, mutation_scale=ms, lw=lw,
                        color=color, zorder=z, shrinkA=1, shrinkB=1,
                        connectionstyle="arc3,rad={}".format(rad), linestyle=ls)
    ax.add_patch(a)
    return a


# ------------------------------------------------------------- mini panels
def thumb(ax, x, y, w, h, kind, seed=0):
    """Small schematic 'photo' standing in for each modality."""
    rng = np.random.default_rng(seed)
    ax.add_patch(Rectangle((x, y), w, h, fc="white", ec="#b9c4d1", lw=0.9, zorder=4))
    cx, cy = x + w / 2, y + h / 2
    if kind == "image":                         # an object with a defect
        ax.add_patch(Circle((cx, cy), min(w, h) * 0.3, fc="#cfd9e4", ec="#8fa2b6",
                            lw=0.8, zorder=5))
        ax.plot([cx - w * .07, cx + w * .10], [cy + h * .06, cy - h * .05],
                color="#c0392b", lw=1.3, zorder=6, solid_capstyle="round")
    elif kind == "rgb3d":                       # depth ramp + surface
        for i in range(9):
            ax.add_patch(Rectangle((x + i * w / 9, y), w / 9, h,
                                   fc=plt.cm.viridis(i / 8), ec="none", zorder=5, alpha=.85))
        ax.add_patch(Circle((cx, cy), min(w, h) * 0.20, fc="none", ec="white",
                            lw=1.1, zorder=6))
    elif kind == "video":                       # frame stack
        for i, dx in enumerate((0.0, 0.045, 0.09)):
            ax.add_patch(Rectangle((x + dx * w, y + dx * h * 0.9), w * .8, h * .8,
                                   fc="white", ec="#8fa2b6", lw=0.8, zorder=5 + i))
        ax.plot([x + w * .28, x + w * .55], [y + h * .35, y + h * .60],
                color="#c0392b", lw=1.3, zorder=9, solid_capstyle="round")
    elif kind == "medical":                     # slice with a lesion
        ax.add_patch(Circle((cx, cy), min(w, h) * 0.36, fc="#20262e", ec="#8fa2b6",
                            lw=0.8, zorder=5))
        ax.add_patch(Circle((cx + w * .09, cy + h * .06), min(w, h) * 0.10,
                            fc="#e8b23a", ec="none", zorder=6))
    elif kind == "heat":                        # output heat map
        g = rng.normal(0, 1, (14, 14))
        g[7:10, 8:11] += 4.2
        ax.imshow(g, extent=(x, x + w, y, y + h), cmap="inferno",
                  aspect="auto", zorder=5, interpolation="bilinear")


def grid_tokens(ax, x, y, w, h, n=6, color=C2, alpha=0.55, lw=0.7):
    for i in range(n):
        for j in range(n):
            ax.add_patch(Rectangle((x + i * w / n, y + j * h / n), w / n * .82, h / n * .82,
                                   fc=color, ec="none", alpha=alpha * (0.45 + .55 * ((i + j) % 3) / 2),
                                   zorder=5))
    ax.add_patch(Rectangle((x, y), w, h, fc="none", ec=color, lw=lw, zorder=6))


# =========================================================================
def build(path_stem: str) -> None:
    fig, ax = plt.subplots(figsize=(16.2, 8.4))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    ax.axis("off")
    fig.patch.set_facecolor("white")

    # ---------------------------------------------------------------- title
    txt(ax, 1.5, 96.5, "CANVAS", size=19, weight="bold", ha="left", color=INK)
    txt(ax, 15.0, 96.6,
        "a three-component multimodal-LLM detector for real-label anomaly detection",
        size=11.5, ha="left", color=MUTED)
    ax.plot([1.5, 98.5], [93.6, 93.6], color=FAINT, lw=1.4, zorder=1)

    # ================================================== INPUTS
    X0 = 1.5
    txt(ax, X0, 89.0, "TEN BENCHMARKS \u00b7 THREE MODALITIES", size=8.2, weight="bold",
        ha="left", color=MUTED)
    mods = [("image",   "RGB photo",     "MVTec-AD \u00b7 VisA \u00b7 LOCO\nMPDD \u00b7 BTAD \u00b7 KolektorSDD2", 74.0),
            ("medical", "MRI / CT / OCT", "BMAD BrainMRI\nLiverCT \u00b7 RESC",                 57.0),
            ("video",   "video clip",     "UCSD Ped2\n(frame-level labels)",                40.0)]
    for kind, name, dsets, y in mods:
        thumb(ax, X0, y, 9.0, 8.4, kind, seed=hash(kind) % 999)
        txt(ax, X0 + 10.0, y + 6.0, name, size=8.6, ha="left", weight="bold")
        txt(ax, X0 + 10.0, y + 2.4, dsets, size=6.9, ha="left", color=MUTED, va="center")
    txt(ax, X0, 31.0,
        "14,793 test items\n8,737 anomalous \u00b7 8,696 with masks\n"
        "every label human-annotated;\nno synthetic defect is ever evaluated",
        size=6.9, ha="left", color=GOLD, style="italic", va="center")

    # ================================================== 1  UMC
    A0, A1 = 24.5, 40.5
    box(ax, A0, 33.0, A1 - A0, 53.5, C1_BG, C1, lw=1.6, r=2.0, z=2)
    txt(ax, (A0 + A1) / 2, 83.6, "①  UMC", size=12, weight="bold", color=C1)
    txt(ax, (A0 + A1) / 2, 80.4, "Unified Modality Canvas", size=8.4, color=C1)

    for i, (lbl, y) in enumerate((("view 1", 68.5), ("view 2", 62.0), ("view 3", 55.5))):
        thumb(ax, A0 + 2.2, y, 5.4, 5.2, ["image", "rgb3d", "video"][i], seed=i)
        txt(ax, A0 + 8.4, y + 2.6, lbl, size=6.6, ha="left", color=MUTED)
    txt(ax, (A0 + A1) / 2, 52.0, "canvas   V × H × W × 3", size=7.6, weight="bold")

    box(ax, A0 + 1.6, 39.0, A1 - A0 - 3.2, 10.5, "white", "#b9c4d1", lw=0.9, r=1.2)
    txt(ax, A0 + 2.6, 47.6, "text card", size=7.0, weight="bold", ha="left", color=C1)
    txt(ax, A0 + 2.6, 44.0,
        "object: metal nut\nnormal: hexagonal nut,\n flat side up, centred hole\npanels: RGB | depth | normals",
        size=6.1, ha="left", color=INK, va="center")

    txt(ax, (A0 + A1) / 2, 35.2, "deterministic · no learned parameters", size=6.6,
        color=MUTED, style="italic")

    bus = A0 - 3.4
    for _, _, _, y in mods:
        ax.plot([X0 + 22.2, bus], [y + 4.2, y + 4.2], color="#9fb0c2", lw=1.0, zorder=1)
    ax.plot([bus, bus], [mods[-1][3] + 4.2, mods[0][3] + 4.2], color="#9fb0c2", lw=1.0, zorder=1)
    arrow(ax, (bus, 60.0), (A0 - 0.5, 60.0), color="#9fb0c2", lw=1.6)

    # ================================================== 2  NPA
    B0, B1 = 44.0, 70.0
    box(ax, B0, 23.6, B1 - B0, 62.9, C2_BG, C2, lw=1.6, r=2.0, z=2)
    txt(ax, (B0 + B1) / 2, 83.6, "②  NPA", size=12, weight="bold", color=C2)
    txt(ax, (B0 + B1) / 2, 80.4, "Normality Prompt Anchoring", size=8.4, color=C2)

    # normal pool
    box(ax, B0 + 1.4, 71.5, 10.4, 6.6, "white", "#b9c4d1", lw=0.9, r=1.0)
    txt(ax, B0 + 6.6, 76.2, "k-shot normal pool", size=6.8, weight="bold")
    txt(ax, B0 + 6.6, 73.4, "train/good only", size=6.2, color=MUTED, style="italic")

    # memory
    box(ax, B0 + 1.4, 56.0, 10.4, 13.0, "white", C2, lw=1.1, r=1.0)
    txt(ax, B0 + 6.6, 66.8, "hierarchical memory  M", size=6.9, weight="bold", color=C2)
    for j, (w, yy) in enumerate(((6, 61.6), (3, 58.2))):
        grid_tokens(ax, B0 + 2.2, yy, 3.4, 2.9, n=w, color=C2)
    txt(ax, B0 + 6.4, 62.9, "1×1  structural", size=5.9, ha="left", color=MUTED)
    txt(ax, B0 + 6.4, 59.5, "2×2 / 4×4  logical", size=5.9, ha="left", color=MUTED)
    arrow(ax, (B0 + 6.6, 71.3), (B0 + 6.6, 69.2), color=C2, lw=1.3)

    # anchors
    box(ax, B0 + 1.4, 44.0, 10.4, 10.0, "white", C2, lw=1.1, r=1.0)
    txt(ax, B0 + 6.6, 52.3, "K normality anchors  A", size=6.9, weight="bold", color=C2)
    for i in range(8):
        ax.add_patch(Circle((B0 + 2.6 + i * 1.15, 49.4), 0.46, fc=C2, ec="none",
                            alpha=0.35 + 0.08 * i, zorder=5))
    txt(ax, B0 + 6.6, 46.6, "k-means on M,  then\nde-objectified vs. text direction",
        size=5.9, color=MUTED, va="center")
    arrow(ax, (B0 + 6.6, 55.8), (B0 + 6.6, 54.2), color=C2, lw=1.3)

    # projector
    proj = Polygon([(B0 + 13.6, 50.6), (B0 + 17.4, 48.9), (B0 + 17.4, 45.1), (B0 + 13.6, 43.4)],
                   closed=True, fc="white", ec=C2, lw=1.2, zorder=4)
    ax.add_patch(proj)
    txt(ax, B0 + 15.5, 47.0, "proj", size=6.4, color=C2, weight="bold")
    txt(ax, B0 + 15.5, 41.9, "4.5 M params\n(the only trainable\npart of the model)", size=5.5, color=MUTED)
    arrow(ax, (B0 + 11.9, 47.0), (B0 + 13.5, 47.0), color=C2, lw=1.3)

    # MLLM
    box(ax, B0 + 13.4, 56.0, 11.2, 21.0, "white", C2, lw=1.3, r=1.2)
    txt(ax, B0 + 19.0, 74.8, "frozen MLLM", size=7.6, weight="bold", color=C2)
    txt(ax, B0 + 19.0, 72.2, "Qwen2.5-VL", size=6.6, color=MUTED)
    for i, (s, c) in enumerate((("<canvas>", "#cfd9e4"), ("<A₁..A₈>", C2),
                                ("<text card>", "#cfd9e4"), ("Yes / No ?", "#f0d9a8"))):
        yy = 68.2 - i * 3.05
        box(ax, B0 + 14.4, yy, 9.2, 2.5, c, "none", lw=0, r=0.7,
            alpha=0.9 if c != C2 else 0.45)
        txt(ax, B0 + 19.0, yy + 1.25, s, size=6.2,
            weight="bold" if i == 1 else "normal")
    txt(ax, B0 + 19.0, 57.2, "score = logit(Yes) − logit(No)", size=5.9, color=MUTED,
        style="italic")
    arrow(ax, (B0 + 17.5, 47.0), (B0 + 19.0, 55.6), color=C2, lw=1.4, rad=-0.25)
    txt(ax, B0 + 21.8, 50.4, "K soft tokens\ninstead of\nN×256 image tokens",
        size=5.8, color=C2, ha="center")

    # outputs of NPA
    txt(ax, (B0 + B1) / 2, 34.6, "residual map  R = 1 − max cos(q, M)", size=7.4,
        weight="bold", color=C2)
    txt(ax, (B0 + B1) / 2, 30.6,
        "semantic evidence  S = softmax(patch · [tₙ, tₐ])  +  gate · MLLM verdict",
        size=7.0, color=C2)
    arrow(ax, (B0 + 1.9, 46.0), (B0 + 3.2, 36.9), color=C2, lw=1.2, rad=0.30)
    arrow(ax, (B0 + 19.0, 55.8), (B0 + 22.6, 32.9), color=C2, lw=1.2, rad=-0.28)
    txt(ax, (B0 + B1) / 2, 26.9,
        "no per-dataset fine-tuning of the LLM   ·   gate = 4·p_R·(1−p_R):\n"
        "the LLM is consulted only in proportion to how undecided the memory already is",
        size=6.3, color=MUTED, style="italic")

    arrow(ax, (A1 + 0.4, 60.0), (B0 - 0.6, 60.0), color="#9fb0c2", lw=1.6)

    # ================================================== 3  RSC
    D0, D1 = 73.5, 89.0
    box(ax, D0, 33.0, D1 - D0, 53.5, C3_BG, C3, lw=1.6, r=2.0, z=2)
    txt(ax, (D0 + D1) / 2, 83.6, "③  RSC", size=12, weight="bold", color=C3)
    txt(ax, (D0 + D1) / 2, 80.4, "Residual–Semantic\nConformal fusion", size=8.4, color=C3)

    steps = [("null standardisation",
              "zᵣ , zₛ from the\nnormal pool only", 68.0),
             ("gate, don’t paint",
              "map = zᵣ + λ·tanh zᵣ ·tanh zₛ\nscore += 0.4·topk(zₛ) + CLS·text", 55.5),
             ("conformal calibration",
              "p = (1+#{sᵢ ≥ s}) / (n+1)\nthreshold p ≤ α  ⇒  FPR ≤ α", 42.5)]
    for i, (h, b, y) in enumerate(steps):
        box(ax, D0 + 1.2, y, D1 - D0 - 2.4, 9.4, "white", C3, lw=1.0, r=1.0)
        txt(ax, (D0 + D1) / 2, y + 7.4, h, size=7.2, weight="bold", color=C3)
        txt(ax, (D0 + D1) / 2, y + 3.6, b, size=6.2, color=INK, va="center")
        if i < 2:
            arrow(ax, ((D0 + D1) / 2, y - 0.3), ((D0 + D1) / 2, y - 2.6), color=C3, lw=1.3)
    txt(ax, (D0 + D1) / 2, 36.0, "one threshold for every\ncategory and dataset", size=6.5,
        color=MUTED, style="italic")
    arrow(ax, (B1 + 0.4, 60.0), (D0 - 0.6, 60.0), color="#9fb0c2", lw=1.6)

    # ================================================== OUTPUT
    E0 = 90.6
    thumb(ax, E0, 62.0, 7.8, 7.4, "heat", seed=3)
    txt(ax, E0 + 3.9, 70.6, "localisation", size=7.2, weight="bold")
    box(ax, E0, 49.0, 7.8, 8.0, "white", "#b9c4d1", lw=1.0, r=1.0)
    txt(ax, E0 + 3.9, 54.6, "p = 0.004", size=8.0, weight="bold", color="#b03a2e")
    txt(ax, E0 + 3.9, 51.4, "calibrated\nanomaly verdict", size=6.2, color=MUTED)
    arrow(ax, (D1 + 0.4, 60.0), (E0 - 0.7, 62.0), color="#9fb0c2", lw=1.4, rad=0.12)
    arrow(ax, (D1 + 0.4, 60.0), (E0 - 0.7, 55.0), color="#9fb0c2", lw=1.4, rad=-0.12)

    # ================================================== problem band
    ax.plot([1.5, 98.5], [22.4, 22.4], color=FAINT, lw=1.4, zorder=1)
    txt(ax, 1.5, 19.6, "EACH COMPONENT SOLVES A DIFFERENT CORE PROBLEM", size=8.2,
        weight="bold", ha="left", color=MUTED)

    probs = [
        (C1, C1_BG, "①  UMC", "Modality heterogeneity",
         "An MLLM reads images and text; the benchmarks are photos, RGB-D scans,\n"
         "video clips and medical volumes.  UMC renders all of them into one\n"
         "canvas + text-card interface, so a single frozen model covers all ten\n"
         "datasets with no per-modality architecture.", 2.0),
        (C2, C2_BG, "②  NPA", "The MLLM has no notion of this object’s normal",
         "Text prompts are too coarse for this PCB layout; reference images cost\n"
         "hundreds of tokens each.  NPA compiles the normal pool into a memory\n"
         "(dense residual) and into K soft tokens spoken in the LLM's own\n"
         "embedding space — normality injected, not described.", 34.0),
        (C3, C3_BG, "③  RSC", "Incomparable streams, undeployable threshold",
         "The residual map is sharp but semantically blind; the semantic map is\n"
         "meaningful but too coarse to localise with.  Measured, not assumed:\n"
         "painting it into the map costs ~6 AUPRO, so it only votes and gates.\n"
         "The output is a conformal p-value with a finite-sample FPR guarantee.", 66.0),
    ]
    for col, bg, tag, head, body, x in probs:
        box(ax, x, 1.4, 31.0, 16.2, bg, col, lw=1.2, r=1.4)
        txt(ax, x + 1.4, 15.4, tag, size=9.0, weight="bold", ha="left", color=col)
        txt(ax, x + 1.4, 12.4, head, size=7.8, weight="bold", ha="left", color=INK)
        txt(ax, x + 1.4, 6.6, body, size=6.4, ha="left", color=INK, va="center")

    os.makedirs(os.path.dirname(path_stem) or ".", exist_ok=True)
    for ext in ("pdf", "svg", "png"):
        fig.savefig("{}.{}".format(path_stem, ext), dpi=260,
                    bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("wrote {}.pdf/.svg/.png".format(path_stem))


if __name__ == "__main__":
    build(os.path.join(os.path.dirname(os.path.abspath(__file__)),
                       "..", "docs", "figures", "canvas_architecture"))
