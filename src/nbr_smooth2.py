"""Honest neighbour smoothing, all single columns + sequential combination; nested lam selection. Same-fold neighbours only for CV."""
import sys, numpy as np, pandas as pd
exec(open("src/nbr_smooth.py").read().split('base = fm(s[:n])')[0])
base = fm(s[:n]); fold = np.zeros(n, int)
for k, (_, b) in enumerate(F): fold[b] = k
raw = pd.concat([pd.read_csv("data/train.csv", dtype=str), pd.read_csv("data/test.csv", dtype=str)], ignore_index=True)
cols = [c for c in raw.columns if c not in ("id", "is_fraud")]
def smooth(st, kv, lam, k=1):
    g = pd.factorize(kv[:n].astype(str) + "#" + pd.Series(fold).astype(str))[0]; cnt = np.bincount(g); sm = np.bincount(g, weights=st)
    mean_ex = np.where(cnt[g] > 1, (sm[g] - st) / np.maximum(cnt[g] - 1, 1), st)
    return st + lam * (cnt[g] - 1) / (cnt[g] - 1 + k) * (mean_ex - st)
lams = (0.0, 0.05, 0.1, 0.15, 0.2)
def nested(stf):
    A = np.array([fm(stf(l)) for l in lams]); nest = [A[np.argmax(np.delete(A, f, 1).mean(1)), f] for f in range(5)]
    return np.mean(nest), sum(np.array(nest) > cur), [lams[np.argmax(np.delete(A, f, 1).mean(1))] for f in range(5)]
st = s[:n].copy(); cur = base.copy(); print("v18a", base.mean().round(5))
res = []
for c in cols:
    m, b5, p = nested(lambda l: smooth(st, raw[c], l)); res.append((m, c, b5, p))
for m, c, b5, p in sorted(res, reverse=True)[:8]: print(f"{c:30s} nested {m:.5f} better {b5}/5 picks {p}")
# greedy sequential: apply best, then re-test others on top
chosen = []
for step in range(3):
    best = None
    for c in cols:
        if c in chosen: continue
        m, b5, p = nested(lambda l: smooth(st, raw[c], l))
        if best is None or m > best[0]: best = (m, c, b5, p)
    if best[0] <= np.mean(cur) + 1e-6: break
    lam = max(set(best[3]), key=best[3].count); st = smooth(st, raw[best[1]], lam); cur = fm(st); chosen.append(best[1])
    print(f"step {step+1}: + {best[1]} (lam {lam}) -> {cur.mean():.5f} better-than-v18a {sum(cur > base)}/5 (nested est {best[0]:.5f})")
