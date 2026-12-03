#!/usr/bin/env python3
"""Collect result JSONs into the paper tables (Markdown + LaTeX + CSV).

Only cells that were actually produced by a run in this repo are filled in;
anything absent is printed as an em dash rather than back-filled from a paper,
so the table never mixes reproduced and quoted numbers without saying so.
"""
from __future__ import annotations

import argparse, glob, json, os, sys
from typing import Any, Dict, List, Optional

def _home(*parts):
    """Workspace root for results, checkpoints and data: $CANVASAD_HOME, default ./work."""
    import os as _os
    return _os.path.join(_os.environ.get("CANVASAD_HOME", "work"), *parts)



METHOD_ORDER = [
    ("patchcore",   "PatchCore",    "CVPR'22",  "full-shot memory"),
    ("winclip",     "WinCLIP",      "CVPR'23",  "zero-shot CLIP"),
    ("winclip+",    "WinCLIP+",     "CVPR'23",  "few-shot CLIP"),
    ("aprilgan",    "APRIL-GAN",    "CVPR-W'23", "trained adapters"),
    ("anomalyclip", "AnomalyCLIP",  "ICLR'24",  "object-agnostic prompts"),
    ("anomalygpt",  "AnomalyGPT",   "AAAI'24",  "MLLM + decoder"),
    ("adaclip",     "AdaCLIP",      "ECCV'24",  "hybrid prompts"),
    ("aaclip",      "AA-CLIP",      "CVPR'25",  "anomaly-aware CLIP"),
    ("bayespfl",    "Bayes-PFL",    "CVPR'25",  "Bayesian prompt flow"),
    ("univad",      "UniVAD",       "CVPR'25",  "training-free unified"),
    ("cops",        "CoPS",         "CVPR'26",  "conditional prompt synthesis"),
    ("anomalyvfm",  "AnomalyVFM",   "CVPR'26",  "language-free VFM"),
    ("canvas_l",    "CANVAS-L (ours)", "-",     "UMC+NPA+RSC, no LLM"),
    ("canvas",      "CANVAS (ours)",   "-",     "UMC+NPA+RSC + MLLM"),
]

DATASET_ORDER = ["mvtec_ad", "visa", "mvtec_loco", "mpdd", "btad", "ksdd2",
                 "ped2", "brainmri", "liverct", "resc", "mvtec_3d", "real_iad"]
PRETTY = {"mvtec_ad": "MVTec-AD", "visa": "VisA", "mvtec_loco": "LOCO", "mpdd": "MPDD",
          "btad": "BTAD", "mvtec_3d": "MVTec 3D-AD", "real_iad": "Real-IAD",
          "ksdd2": "KSDD2", "brainmri": "BrainMRI", "liverct": "LiverCT",
          "resc": "RESC", "ped2": "Ped2"}


def load(root: str) -> Dict[str, Dict[str, Any]]:
    out: Dict[str, Dict[str, Any]] = {}
    for p in glob.glob(os.path.join(root, "*", "*.json")):
        method = os.path.basename(os.path.dirname(p))
        with open(p, encoding="utf-8") as fh:
            r = json.load(fh)
        out.setdefault(method, {})[r["dataset"]] = r
    return out


def cell(r: Optional[Dict[str, Any]], metric: str) -> str:
    """`U-<M>` reads the unified (all-categories-pooled) protocol instead of the
    per-category mean.  Component 3 is expected to move that number and to leave
    the per-category one alone, so both are reported side by side."""
    if not r:
        return "--"
    if metric.startswith("U-"):
        v = (r.get("unified") or {}).get(metric[2:])
    else:
        v = r.get("mean", {}).get(metric)
    if v is None or v != v:
        return "--"
    return "{:.1f}".format(v)


def table(res, metric: str, datasets: List[str], fmt: str = "md") -> str:
    heads = ["Method", "Venue"] + [PRETTY.get(d, d) for d in datasets] + ["Mean"]
    rows = []
    for key, name, venue, _ in METHOD_ORDER:
        if key not in res:
            continue
        cs = [cell(res[key].get(d), metric) for d in datasets]
        # mark cells produced by an auxiliary-trained checkpoint with its source
        for i, d in enumerate(datasets):
            r = res[key].get(d) or {}
            if r.get("aux_train") and cs[i] != "--":
                cs[i] += "*" if r["aux_train"] != "mvtec_ad" else ""
        # cells may carry a trailing "*" marking a VisA-trained checkpoint
        vals = [float(c.rstrip("*")) for c in cs if c.rstrip("*") not in ("", "--")]
        rows.append([name, venue] + cs + ["{:.1f}".format(sum(vals) / len(vals)) if vals else "--"])
    if not rows:
        return "(no results)"
    if fmt == "latex":
        out = ["\\begin{tabular}{ll" + "c" * (len(heads) - 2) + "}", "\\toprule",
               " & ".join(heads) + " \\\\", "\\midrule"]
        out += [" & ".join(r) + " \\\\" for r in rows]
        out += ["\\bottomrule", "\\end{tabular}"]
        return "\n".join(out)
    if fmt == "csv":
        return "\n".join([",".join(heads)] + [",".join(r) for r in rows])
    w = [max(len(h), max((len(r[i]) for r in rows), default=0)) for i, h in enumerate(heads)]
    line = "| " + " | ".join(h.ljust(w[i]) for i, h in enumerate(heads)) + " |"
    sep = "|" + "|".join("-" * (x + 2) for x in w) + "|"
    body = ["| " + " | ".join(r[i].ljust(w[i]) for i in range(len(heads))) + " |" for r in rows]
    return "\n".join([line, sep] + body)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default=_home("results"))
    ap.add_argument("--metrics", default="I-AUROC,P-AUROC,AUPRO,I-AP,U-I-AUROC")
    ap.add_argument("--fmt", default="md", choices=["md", "latex", "csv"])
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    res = load(a.results)
    if not res:
        print("no results under", a.results)
        return 1
    ds = [d for d in DATASET_ORDER if any(d in v for v in res.values())]
    chunks = []
    for m in a.metrics.split(","):
        chunks.append("\n### {}\n".format(m))
        chunks.append(table(res, m, ds, a.fmt))
    txt = "\n".join(chunks)
    print(txt)
    if a.out:
        os.makedirs(os.path.dirname(a.out), exist_ok=True)
        with open(a.out, "w", encoding="utf-8") as fh:
            fh.write(txt + "\n")
        print("\n->", a.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
