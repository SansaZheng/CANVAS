#!/usr/bin/env python3
"""Report what is actually on disk for each benchmark: categories, test-split
sizes, normal/anomalous counts, and how many anomalous test items carry a
pixel mask.  Numbers in the paper tables come from here, not from memory."""
from __future__ import annotations
import argparse, json, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from canvasad.data.builder import SPECS, available, build_dataset, data_root


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", default=None)
    a = ap.parse_args()
    have = available()
    rows = []
    print("{:12s} {:>4s} {:>7s} {:>7s} {:>7s} {:>7s} {:>7s}".format(
        "dataset", "cat", "test", "normal", "anom", "masks", "train"))
    for k, spec in SPECS.items():
        if not have.get(k):
            print("{:12s}  -- not on disk --".format(k))
            continue
        try:
            ds = build_dataset(k, split="test")
            items = getattr(ds, "items", None)
            if items is None:
                # video datasets index clips, not files: count the clips and use
                # the frame-level ground truth to say how many are anomalous
                n = len(ds)
                na = nm = 0
                for i in range(n):
                    smp = ds[i]
                    na += int(smp.label)
                    nm += int(smp.label == 1 and smp.mask is not None)
            else:
                n = len(items)
                na = sum(1 for it in items if it["label"] == 1)
                nm = sum(1 for it in items if it["label"] == 1 and it.get("masks"))
            ntr = sum(len(ds.normal_pool(c)) for c in ds.categories)
            row = dict(dataset=k, pretty=spec.pretty, modality=spec.modality,
                       domain=spec.domain, year=spec.year, source=spec.source,
                       categories=len(ds.categories), cat_names=list(ds.categories),
                       n_test=n, n_normal=n - na, n_anomalous=na,
                       n_with_mask=nm, n_train_normal=ntr)
            rows.append(row)
            print("{:12s} {:4d} {:7d} {:7d} {:7d} {:7d} {:7d}".format(
                k, len(ds.categories), n, n - na, na, nm, ntr))
        except Exception as e:
            print("{:12s}  ERROR {}: {}".format(k, type(e).__name__, str(e)[:80]))
    if a.json:
        os.makedirs(os.path.dirname(a.json) or ".", exist_ok=True)
        with open(a.json, "w", encoding="utf-8") as fh:
            json.dump(rows, fh, indent=2, ensure_ascii=False)
        print("\n->", a.json)
    return 0


if __name__ == "__main__":
    sys.exit(main())
