"""29 Nov: re-tune honest same-fold smoothing (hours / balance-int / distance, then scan other exact keys) on the CURRENT v68 OOF score
(mix + Wall), zones applied after. Nested lambda selection."""
import numpy as np, pandas as pd, itertools
exec(open("src/cv_ideas29.py").read().split("K = list(C)")[0])
mixf = .125 * C["st"] + .125 * C["sam2"] + .25 * C["g12"] + .5 * C["gcv"]; S = .7 * lgr(mixf) + .3 * C["wall"]
fold = np.zeros(n, int)
for k_, (_, b) in enumerate(F): fold[b] = k_
raw = pd.read_csv("data/train.csv", dtype=str)
def smooth(st, kv, lam, k=1):
    g = pd.factorize(pd.Series(kv).astype(str) + "#" + pd.Series(fold).astype(str))[0]; cnt = np.bincount(g); sm = np.bincount(g, weights=st)
    me = np.where(cnt[g] > 1, (sm[g] - st) / np.maximum(cnt[g] - 1, 1), st); return st + lam * (cnt[g] - 1) / (cnt[g] - 1 + k) * (me - st)
KH, KB, KD = raw.hours_since_last_txn.values, raw.account_balance_usd.str.split(".").str[0].values, raw.distance_from_home_km.values
cur = fz(smooth(smooth(smooth(S, KH, .1), KB, .1), KD, .05)); none = fz(S)
print(f"no smoothing {none.mean():.6f} | current (0.1/0.1/0.05) {cur.mean():.6f} ({(cur.mean()-none.mean())*1e5:+.2f}e-5, {(cur>none).sum()}/5)", flush=True)
L3 = [0, .05, .1, .15, .2]; grid = list(itertools.product(L3, L3, [0, .05, .1]))
A = np.array([fz(smooth(smooth(smooth(S, KH, a), KB, b), KD, c)) for a, b, c in grid])
nest = np.array([A[np.argmax(np.delete(A, f, 1).mean(1)), f] for f in range(5)])
print("in-sample best", grid[int(np.argmax(A.mean(1)))], f"{A.mean(1).max():.6f}", "| nested", f"{nest.mean():.6f} ({(nest.mean()-cur.mean())*1e5:+.2f}e-5 vs current, {(nest>cur).sum()}/5)",
      "picks", [grid[int(np.argmax(np.delete(A, f, 1).mean(1)))] for f in range(5)], flush=True)
S3 = smooth(smooth(smooth(S, KH, .1), KB, .1), KD, .05)
res = []
for c in [x for x in raw.columns if x not in ("id", "is_fraud")]:
    for nm, kv in [(c, raw[c].values), (c + ":int", raw[c].str.split(".").str[0].values)]:
        if nm.endswith(":int") and not raw[c].str.contains(r"\.").any(): continue
        B = np.array([fz(smooth(S3, kv, l)) for l in [0, .03, .05, .1]]); nn = np.array([B[np.argmax(np.delete(B, f, 1).mean(1)), f] for f in range(5)])
        res.append(((nn.mean() - cur.mean()) * 1e5, nm, (nn > cur).sum()))
for g_, nm, k_ in sorted(res, reverse=True)[:8]: print(f"extra key {nm:30s} nested {g_:+.2f}e-5 ({k_}/5)", flush=True)
