"""The kill gate: is the violation a distribution, or is carpet an anecdote?

Three changes from every earlier run, each of which only became possible once
the full train pool was dumped:

  n = 100, not 16.  n=16 was inherited from the few-shot protocol and has
    nothing to do with a calibration study.  It leaves 17 attainable p-levels
    with a floor of 1/17 = 0.059, so alpha = 0.05 is literally unreachable.

  1000 calibration draws, not 5.  A draw is a re-partition of cached scores,
    so marginalising over the draw - which is the quantity Proposition 1 is
    stated over - costs nothing.

  A sign test across categories, not a one-sample z against nominal.  Under
    exact validity the realized rate sits AT alpha, so the number of categories
    landing above nominal is Binomial(N, 1/2).  That aggregates power across
    categories instead of drowning it in between-category variance.

Levels are placed exactly on the attainable grid k/(n+1) so that discreteness
contributes no bias of its own.
"""
import glob, json, math, os, sys
import numpy as np

def _home(*parts):
    """Workspace root for results, checkpoints and data: $CANVASAD_HOME, default ./work."""
    import os as _os
    return _os.path.join(_os.environ.get("CANVASAD_HOME", "work"), *parts)



N_CAL, B, SEED = 100, 1000, 0
KS = [5, 10, 20]                       # alpha = k/(n+1): .0495 .0990 .1980
ALPHAS = [k / (N_CAL + 1) for k in KS]


def binom_p_two_sided(k, n, p=0.5):
    """exact two-sided binomial test"""
    if n == 0:
        return 1.0
    from math import comb
    pmf = [comb(n, i) * p ** i * (1 - p) ** (n - i) for i in range(n + 1)]
    obs = pmf[k]
    return min(1.0, sum(v for v in pmf if v <= obs * (1 + 1e-9)))


rows = {}
for f in sorted(glob.glob(_home("scores_*.json"))):
    o = json.load(open(f))
    if o.get("_failed"):
        print(f"REFUSED {os.path.basename(f)}: {len(o['_failed'])} failed cats")
        continue
    det = o["_scorer"]
    rng = np.random.default_rng(SEED)
    per = {}
    for ds, cats in o["data"].items():
        for cat, d in cats.items():
            pool = np.asarray(d["pool"], dtype=np.float64)
            test = np.asarray(d["test"], dtype=np.float64)
            if pool.size < N_CAL + 10 or test.size == 0:
                continue
            norm = test[test[:, 1] == 0][:, 0]      # NORMAL test images only
            if norm.size < 10:
                continue
            acc = np.zeros(len(KS))
            for _ in range(B):
                cal = np.sort(rng.choice(pool, N_CAL, replace=False))
                # p = (1 + #{cal >= s}) / (n+1)
                n_ge = N_CAL - np.searchsorted(cal, norm, side="left")
                p = (1.0 + n_ge) / (N_CAL + 1.0)
                for i, a in enumerate(ALPHAS):
                    acc[i] += float((p <= a + 1e-12).mean())
            per[f"{ds}/{cat}"] = (acc / B, norm.size)
    rows[det] = per
    print(f"loaded {det}: {len(per)} categories")

print()
print("=" * 78)
print(f"MARGINAL REALIZED FALSE-ALARM RATE   n_cal={N_CAL}  draws={B}")
print("=" * 78)
print(f"  {'detector':12s} {'cats':>4s} | " +
      "  ".join(f"a={a:.4f}  above  p" for a in ALPHAS))
for det, per in rows.items():
    cells = []
    for i, a in enumerate(ALPHAS):
        rs = np.array([v[0][i] for v in per.values()])
        above = int((rs > a).sum()); n = len(rs)
        cells.append(f"{rs.mean():.4f}  {above:2d}/{n:2d}  {binom_p_two_sided(above, n):.1e}")
    print(f"  {det:12s} {len(per):4d} | " + "  ".join(cells))

print()
print("SHARED vs DETECTOR-SPECIFIC  (category above nominal at a=%.4f)" % ALPHAS[0])
dets = list(rows)
common = set(rows[dets[0]])
for d in dets[1:]:
    common &= set(rows[d])
print(f"  {len(common)} categories measured by all {len(dets)} detectors")
shared, specific = [], []
for c in sorted(common):
    flags = [rows[d][c][0][0] > ALPHAS[0] for d in dets]
    if all(flags):
        shared.append(c)
    elif any(flags):
        specific.append((c, sum(flags)))
print(f"  SHARED (all {len(dets)} detectors above nominal): {len(shared)}")
for c in shared:
    vals = "  ".join(f"{rows[d][c][0][0]:.3f}" for d in dets)
    print(f"    {c:28s} {vals}   [{' '.join(dets)}]")
print(f"  PARTIAL (some but not all): {len(specific)}")
for c, k in sorted(specific, key=lambda t: -t[1])[:10]:
    vals = "  ".join(f"{rows[d][c][0][0]:.3f}" for d in dets)
    print(f"    {c:28s} {vals}   {k}/{len(dets)}")

print()
print("CALIBRATION DEBT: alpha you must REQUEST to realize 0.05")
for det, per in rows.items():
    worst = sorted(per.items(), key=lambda kv: -kv[1][0][0])[:3]
    s = "  ".join(f"{c.split('/')[-1]}:{v[0][0]/ALPHAS[0]:.1f}x" for c, v in worst)
    print(f"  {det:12s} worst inflation  {s}")
