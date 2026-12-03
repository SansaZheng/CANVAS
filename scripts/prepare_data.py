#!/usr/bin/env python3
"""Normalise every downloaded archive into one folder convention.

    <DATA>/<dataset>/<category>/train/good/*
                               /test/<defect>/*
                               /ground_truth/<defect>/*

MVTec-AD, MPDD, BTAD, LOCO and BMAD already use it (or a trivial variant);
VisA ships as HuggingFace parquet and UCSD Ped2 as .tif frame folders, so those
two get real converters.  Converting once, up front, means the loaders, the ten
baselines and CANVAS all read byte-identical inputs.

Usage:  python scripts/prepare_data.py <step> --data-root $CANVASAD_HOME/ad_data
"""
from __future__ import annotations

import argparse
import io
import os
import re
import shutil
import sys
from typing import Dict, List, Optional, Tuple

import numpy as np
from PIL import Image

def _home(*parts):
    """Workspace root for results, checkpoints and data: $CANVASAD_HOME, default ./work."""
    import os as _os
    return _os.path.join(_os.environ.get("CANVASAD_HOME", "work"), *parts)



VISA_CATS = ["candle", "capsules", "cashew", "chewinggum", "fryum", "macaroni1",
             "macaroni2", "pcb1", "pcb2", "pcb3", "pcb4", "pipe_fryum"]


def log(*a):
    print(*a, flush=True)


# ---------------------------------------------------------------------------
def visa_from_parquet(src: str, dst: str) -> None:
    """HF parquet (image, mask, label) -> MVTec layout.

    VisA's own `1cls.csv` protocol puts *only normal* images in train and both
    classes in test; the parquet split already encodes exactly that, so we keep
    row order and split membership verbatim and no re-partitioning happens here.
    """
    import pyarrow.parquet as pq

    for cat in VISA_CATS:
        for split in ("train", "test"):
            p = os.path.join(src, "{}.{}.parquet".format(cat, split))
            if not os.path.exists(p):
                log("  missing", p)
                continue
            t = pq.read_table(p).to_pydict()
            n = len(t["label"])
            for i in range(n):
                lab = int(t["label"][i])
                defect = "good" if lab == 0 else "anomaly"
                sub = os.path.join(dst, cat, split, defect)
                os.makedirs(sub, exist_ok=True)
                name = "{:04d}.JPG".format(i)
                with open(os.path.join(sub, name), "wb") as fh:
                    fh.write(t["image"][i]["bytes"])
                m = t["mask"][i]
                if lab == 1 and m is not None and m.get("bytes"):
                    gt = os.path.join(dst, cat, "ground_truth", defect)
                    os.makedirs(gt, exist_ok=True)
                    with open(os.path.join(gt, name.replace(".JPG", ".png")), "wb") as fh:
                        fh.write(m["bytes"])
            log("  visa {:12s} {:5s} n={}".format(cat, split, n))


# ---------------------------------------------------------------------------
def ped2_from_ucsd(src: str, dst: str, clip_len: int = 16, stride: int = 8) -> None:
    """UCSD Ped2 -> clip folders + a frame-level label file.

    Ped2's ground truth is per *frame*; we cut each test video into overlapping
    clips and keep the frame indices so a clip-level score can be scattered back
    onto frames, which is how every video AD paper reports Ped2 (frame AUC).
    """
    base = None
    for cand in ("UCSDped2", os.path.join("UCSD_Anomaly_Dataset.v1p2", "UCSDped2")):
        if os.path.isdir(os.path.join(src, cand)):
            base = os.path.join(src, cand)
            break
    if base is None:
        log("  ped2: source not found under", src)
        return
    gt_dir = os.path.join(base, "Test")
    os.makedirs(dst, exist_ok=True)

    def frames(d: str) -> List[str]:
        return sorted(os.path.join(d, f) for f in os.listdir(d)
                      if f.lower().endswith((".tif", ".jpg", ".png", ".bmp")))

    for split, out in (("Train", "train"), ("Test", "test")):
        sdir = os.path.join(base, split)
        for v in sorted(os.listdir(sdir)):
            vd = os.path.join(sdir, v)
            if not os.path.isdir(vd) or v.endswith("_gt"):
                continue
            fs = frames(vd)
            if not fs:
                continue
            gtd = os.path.join(gt_dir, v + "_gt")
            gt = np.zeros(len(fs), dtype=np.uint8)
            if os.path.isdir(gtd):
                for i, gf in enumerate(frames(gtd)[:len(fs)]):
                    gt[i] = int(np.asarray(Image.open(gf)).max() > 0)
            od = os.path.join(dst, out, v)
            os.makedirs(od, exist_ok=True)
            for f in fs:
                shutil.copy2(f, os.path.join(od, os.path.basename(f)))
            np.save(os.path.join(od, "frame_labels.npy"), gt)
            log("  ped2 {:8s} {:12s} frames={} anom={}".format(out, v, len(fs), int(gt.sum())))


# ---------------------------------------------------------------------------
def flatten_single_dir(root: str) -> str:
    """Archives often unzip into one extra wrapper folder; descend through it."""
    while True:
        entries = [e for e in os.listdir(root) if not e.startswith((".", "__MACOSX"))]
        if len(entries) == 1 and os.path.isdir(os.path.join(root, entries[0])):
            root = os.path.join(root, entries[0])
            continue
        return root


def btad_normalise(src: str, dst: str) -> None:
    """BTAD uses `ok`/`ko` and per-product numeric folders; rename into
    good/anomaly + ground_truth so one loader covers it."""
    src = flatten_single_dir(src)
    for cat in sorted(os.listdir(src)):
        cd = os.path.join(src, cat)
        if not os.path.isdir(cd):
            continue
        for split in ("train", "test"):
            sd = os.path.join(cd, split)
            if not os.path.isdir(sd):
                continue
            for defect in sorted(os.listdir(sd)):
                name = {"ok": "good", "ko": "anomaly"}.get(defect, defect)
                out = os.path.join(dst, cat, split, name)
                os.makedirs(out, exist_ok=True)
                for f in sorted(os.listdir(os.path.join(sd, defect))):
                    shutil.copy2(os.path.join(sd, defect, f), os.path.join(out, f))
        gd = os.path.join(cd, "ground_truth")
        if os.path.isdir(gd):
            for defect in sorted(os.listdir(gd)):
                name = {"ok": "good", "ko": "anomaly"}.get(defect, defect)
                out = os.path.join(dst, cat, "ground_truth", name)
                os.makedirs(out, exist_ok=True)
                for f in sorted(os.listdir(os.path.join(gd, defect))):
                    shutil.copy2(os.path.join(gd, defect, f), os.path.join(out, f))
        log("  btad", cat)


def move_tree(src: str, dst: str) -> None:
    src = flatten_single_dir(src)
    if os.path.abspath(src) == os.path.abspath(dst):
        return
    os.makedirs(os.path.dirname(dst.rstrip("/")), exist_ok=True)
    if os.path.exists(dst):
        shutil.rmtree(dst)
    shutil.move(src, dst)
    log("  moved ->", dst)


# ---------------------------------------------------------------------------
def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["visa", "ped2", "btad", "move", "all"])
    ap.add_argument("--data-root", default=_home("ad_data"))
    ap.add_argument("--src", default=None)
    ap.add_argument("--dst", default=None)
    a = ap.parse_args()
    R = a.data_root
    D = os.path.join(R, "datasets")
    os.makedirs(D, exist_ok=True)

    if a.step in ("visa", "all"):
        log("[visa]")
        visa_from_parquet(a.src or os.path.join(R, "visa_parquet"),
                          a.dst or os.path.join(D, "visa"))
    if a.step in ("ped2", "all"):
        log("[ped2]")
        ped2_from_ucsd(a.src or os.path.join(R, "raw", "ucsd"),
                       a.dst or os.path.join(D, "ped2"))
    if a.step in ("btad", "all"):
        log("[btad]")
        btad_normalise(a.src or os.path.join(R, "raw", "btad"),
                       a.dst or os.path.join(D, "btad"))
    if a.step == "move":
        move_tree(a.src, a.dst)
    return 0


if __name__ == "__main__":
    sys.exit(main())
