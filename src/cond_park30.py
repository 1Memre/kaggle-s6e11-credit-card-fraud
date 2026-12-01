"""30 Nov: CONDITIONAL parking of zero-fraud cells: park a cell row only if base already ranks it below percentile p. Nested (cells & p chosen on 4 folds)."""
import numpy as np, pandas as pd, itertools
from sklearn.metrics import roc_auc_score
exec(open("src/cell_zones30b.py").read().split("ya = y.astype(bool)")[0])
ya = y.astype(bool)
PS = [.05, .1, .2, .3, .4, .5]
pct = np.zeros(n)
for a, b in F: pct[b] = (rankdata(v76[b]) - .5) / len(b)   # within-fold percentile (test-like)
R = np.zeros((len(PS), 5)); info = {}
for k, (a, b) in enumerate(F):
    ina = np.zeros(n, bool); ina[a] = True; pk = np.zeros(n, bool)
    for i, j in pairs:
        m = P[i] & P[j]
        if (m & ina).sum() >= 600 and not (m & ina & ya).any(): pk |= m
    pk &= ~ze
    for pi, p in enumerate(PS):
        park = pk & (pct < p); s = v76.copy()
        if park.any(): s[park] = s[~(ze | park)].min() - 5 + rankdata(s[park]) / park.sum()
        R[pi, k] = roc_auc_score(y[b], s[b]) - base[k]
        hb = park.copy(); hb[a] = False; info[(p, k)] = (hb.sum(), y[hb].sum())
for pi, p in enumerate(PS):
    print(f"p<{p}: {R[pi].mean()*1e5:+.2f} ({(R[pi]>0).sum()}/5) {np.round(R[pi]*1e5,1)} held parked {sum(info[(p,k)][0] for k in range(5))} frauds {sum(info[(p,k)][1] for k in range(5))}", flush=True)
d = []
for k in range(5):
    o = [j for j in range(5) if j != k]; d.append(R[int(np.argmax(R[:, o].mean(1))), k])
d = np.array(d) * 1e5; print(f"NESTED {d.mean():+.2f} ({(d>0).sum()}/5) {np.round(d,1)}")
