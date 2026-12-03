#!/usr/bin/env python3
"""Assert that every headline number in the manuscripts traces to a source doc.

Written after a real drift: the cross-dataset PatchCore figure (79.16) was
updated in all three manuscript variants but never backfilled into the
experiment log it was supposed to come from, so the paper asserted a number its
own evidence file did not contain. Run this before any submission.
"""
from __future__ import annotations
import io, os, sys

CLAIMS = {
    "cross-dataset CANVAS-L": "82.78", "cross-dataset raw": "69.19",
    "cross-dataset PatchCore": "79.16", "cross-dataset UniVAD": "76.19",
    "cross-dataset WinCLIP+": "71.14", "calibration delta": "13.59",
    "MVTec seeds mean": "96.19", "VisA seeds mean": "87.44",
    "LOCO seeds mean": "71.24", "DINOv2 MVTec": "96.40", "CLIP MVTec": "96.43",
    "MLLM trained mean": "0.16", "LiverCT MLLM gain": "6.3",
    "alpha floor n": "99", "VisA tile2": "91.4", "MVTec tile2": "97.7",
}
HERE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "docs")
SOURCES = ["reviewer_experiments.md", "sweep_results.md"]
MANUSCRIPTS = ["manuscript.md", "manuscript_kbs.md", "manuscript_ins.md"]


def main() -> int:
    src = "\n".join(io.open(os.path.join(HERE, f), encoding="utf-8").read()
                    for f in SOURCES if os.path.exists(os.path.join(HERE, f)))
    texts = {m: io.open(os.path.join(HERE, m), encoding="utf-8").read()
             for m in MANUSCRIPTS if os.path.exists(os.path.join(HERE, m))}
    bad = 0
    print("%-26s %-8s %-8s %s" % ("claim", "value", "sourced", "manuscripts"))
    for name, val in CLAIMS.items():
        ok = val in src
        bad += 0 if ok else 1
        print("%-26s %-8s %-8s %s%s" % (
            name, val, "yes" if ok else "NO",
            " ".join("Y" if val in t else "-" for t in texts.values()),
            "" if ok else "   <-- unsourced"))
    base = texts.get("manuscript.md", "")
    for m, t in texts.items():
        for probe in CLAIMS.values():
            if (probe in base) != (probe in t):
                print("  DRIFT %-10s %s" % (probe, m)); bad += 1
    print("\n%d problem(s)" % bad)
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
