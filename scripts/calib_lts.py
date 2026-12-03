# -*- coding: utf-8 -*-
"""LTS under a REALISTIC deployment defect rate.

Both failed attempts assumed the deployment pool's low tail is essentially
free of anomalies.  On these benchmarks it is not: the median category is 71%
anomalous (27 of 34 above 50%, max 0.87), because the test splits were built
to supply many defect examples for evaluation, not to look like a production
line.  A real line runs at 1-5%.

So the deployment pool is resampled to a target defect rate - every normal
kept, anomalies subsampled - and the method is evaluated in the regime it is
actually meant for.  The evaluation half keeps its true composition, so FPR
and TPR remain measured on unmodified data.
"""
import glob, json
import numpy as np

def _home(*parts):
    """Workspace root for results, checkpoints and data: $CANVASAD_HOME, default ./work."""
    import os as _os
    return _os.path.join(_os.environ.get("CANVASAD_HOME", "work"), *parts)



ALPHA, REPS, SEED, ANCH = 0.05, 200, 0, 0.10
PIS = [0.01, 0.05, 0.10, 0.30]


def cq(x, u):
    x = np.sort(np.asarray(x, float)); n = x.size
    if n == 0: return float("inf")
    k = int(np.ceil((n + 1) * min(max(u, 0.0), 1.0)))
    return float("inf") if k > n else float(x[k - 1])


def eq(x, u):
    return float(np.quantile(np.asarray(x, float), min(max(u, 1e-6), 1.0)))


def run_cat(pool, test, rng):
    s, y = test[:, 0], test[:, 1].astype(int)
    idx = rng.permutation(len(s)); h = len(s) // 2
    dep, ev = idx[:h], idx[h:]
    y_dep = y[dep]
    ne, ae = s[ev][y[ev] == 0], s[ev][y[ev] == 1]
    if ne.size < 5 or ae.size < 5: return None
    dep_n, dep_a = s[dep][y_dep == 0], s[dep][y_dep == 1]
    if dep_n.size < 15: return None
    cal = rng.choice(pool, min(100, pool.size), replace=False)
    base = cq(cal, 1 - ALPHA)
    f = lambda t: (float(np.mean(ne > t)), float(np.mean(ae > t)))
    out = {"train": f(base)}
    for pi in PIS:
        k = int(round(pi / (1 - pi) * dep_n.size))
        k = min(k, dep_a.size)
        pool_dep = np.concatenate([dep_n, rng.choice(dep_a, k, replace=False)]) \
            if k > 0 else dep_n
        d = eq(pool_dep, ANCH) - eq(pool, ANCH / (1 - pi))
        out[f"lts@{pi}"] = f(base + d)
    out["oracle"] = f(cq(dep_n, 1 - ALPHA))
    return out


M = ["train"] + [f"lts@{p}" for p in PIS] + ["oracle"]
print(f"alpha={ALPHA}  deployment pool resampled to a realistic defect rate\n")
# FPR and inflation are TARGET metrics, not monotone ones: landing below
# nominal is over-conservative and throws away detection power, so marking
# them with a down arrow would be wrong.  They carry their target instead,
# and |1-infl| is the monotone summary that does take an arrow.
UP, DN, TO = "↑", "↓", "→"
H = ("  %-12s %-14s %10s %13s %11s %8s" %
     ("detector", "method", "FPR (%s.05)" % TO, "infl (%s1.00)" % TO,
      "|1-infl| %s" % DN, "TPR %s" % UP))
print(H)
for fp in sorted(glob.glob(_home("scores_*.json"))):
    if "_visa" in fp: continue
    o = json.load(open(fp))
    if o.get("_failed"): continue
    rng = np.random.default_rng(SEED)
    agg = {m: [] for m in M}
    for ds, cats in o["data"].items():
        for cat, d in cats.items():
            pool = np.asarray(d["pool"], float); test = np.asarray(d["test"], float)
            if pool.size < 30 or test.size < 30: continue
            acc = {m: [] for m in M}
            for _ in range(REPS):
                r = run_cat(pool, test, rng)
                if r is None: continue
                for m in M: acc[m].append(r[m])
            for m in M:
                if acc[m]: agg[m].append(np.mean(acc[m], axis=0))
    for m in M:
        if not agg[m]: continue
        fpr, tpr = np.mean(agg[m], axis=0)
        star = "  <-- ours" if m.startswith("lts@0.05") else ""
        infl = fpr / ALPHA
        print(f"  {o['_scorer']:12s} {m:14s} {fpr:10.4f} {infl:12.2f}x "
              f"{abs(1 - infl):11.2f} {tpr:8.4f}{star}")
    print()
