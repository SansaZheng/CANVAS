#!/usr/bin/env python3
"""Find (method, dataset) cells with no result JSON and re-run just those.

Long benchmark sweeps lose cells to transient causes - a shared GPU filling up,
a loader bug fixed after that method already ran.  Re-running the whole grid to
recover three cells is wasteful, and quietly leaving them blank makes the table
look like a design choice.  This walks the grid, prints exactly what is missing,
and (unless --dry-run) runs only those.
"""
from __future__ import annotations

import argparse, os, subprocess, sys
from typing import Dict, List

def _home(*parts):
    """Workspace root for results, checkpoints and data: $CANVASAD_HOME, default ./work."""
    import os as _os
    return _os.path.join(_os.environ.get("CANVASAD_HOME", "work"), *parts)



ALL_METHODS = ["canvas_l", "canvas", "patchcore", "winclip", "winclip+", "aprilgan",
               "anomalyclip", "anomalygpt", "adaclip", "aaclip", "bayespfl",
               "univad", "cops", "anomalyvfm"]
ALL_DATASETS = ["mvtec_ad", "visa", "mvtec_loco", "mpdd", "btad", "ksdd2", "ped2",
                "brainmri", "liverct", "resc"]
NEEDS_MLLM = {"canvas", "anomalygpt"}
TRAINED = {"aprilgan", "anomalyclip", "adaclip", "aaclip", "bayespfl", "cops"}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default=_home("results"))
    ap.add_argument("--methods", default=",".join(ALL_METHODS))
    ap.add_argument("--datasets", default=",".join(ALL_DATASETS))
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--dataset-order", default=None,
                    help="comma-separated datasets to try FIRST, so that a run that "
                         "is cut short still produced the cheap, high-value cells")
    ap.add_argument("--python", default=sys.executable)
    a = ap.parse_args()

    methods = [m for m in a.methods.split(",") if m]
    datasets = [d for d in a.datasets.split(",") if d]
    missing: Dict[str, List[str]] = {}
    for m in methods:
        for d in datasets:
            if not os.path.exists(os.path.join(a.results, m, d + ".json")):
                missing.setdefault(m, []).append(d)

    done = sum(1 for m in methods for d in datasets
               if os.path.exists(os.path.join(a.results, m, d + ".json")))
    print("grid {}x{} = {} cells; {} present, {} missing".format(
        len(methods), len(datasets), len(methods) * len(datasets), done,
        len(methods) * len(datasets) - done))
    for m, ds in sorted(missing.items()):
        print("  {:14s} missing: {}".format(m, ",".join(ds)))
    if a.dry_run or not missing:
        return 0

    here = os.path.dirname(os.path.abspath(__file__))
    order = a.dataset_order.split(",") if a.dataset_order else datasets
    rank = {d: i for i, d in enumerate(order)}
    for m, ds in sorted(missing.items()):
        ds = sorted(ds, key=lambda d: rank.get(d, len(rank)))
        cmd = [a.python, os.path.join(here, "run_bench.py"),
               "--methods", m, "--datasets", ",".join(ds), "--k-shot", "4",
               "--out", a.results]
        if m in TRAINED:
            cmd += ["--aux", "mvtec_ad", "--aux-alt", "visa"]
        print("\n$ " + " ".join(cmd), flush=True)
        subprocess.run(cmd, check=False)
    return 0


if __name__ == "__main__":
    sys.exit(main())
