"""How does the best smoothing strength depend on the neighbour pool size? In CV, form groups from a random fraction q of the
same-fold rows (q = 0.25, 0.5, 1.0) and find the best lambda (hours exact, then balance int). Test pools are ~2.1x a fold."""
import numpy as np, pandas as pd
src = open("src/nbr_smooth3.py").read(); exec(src.split("st0 = smooth(")[0])
H = raw["hours_since_last_txn"].values[:n]; B = raw["account_balance_usd"].str.split(".").str[0].values[:n]
rng = np.random.default_rng(0)
def smooth_pool(st, kv, lam, pool):   # neighbours: same fold AND in pool (row itself always kept)
    key = pd.Series(kv).astype(str) + "#" + pd.Series(fold).astype(str)
    g = pd.factorize(key)[0]; w = pool.astype(float); cnt = np.bincount(g, weights=w); sm = np.bincount(g, weights=st * w)
    cnt_ex = cnt[g] - w; sm_ex = sm[g] - st * w; me = np.where(cnt_ex > 0, sm_ex / np.maximum(cnt_ex, 1e-9), st)
    return st + lam * cnt_ex / (cnt_ex + 1) * (me - st)
lams = (0.0, 0.05, 0.1, 0.15, 0.2, 0.3, 0.4)
for q in (0.25, 0.5, 1.0):
    pool = rng.random(n) < q if q < 1 else np.ones(n, bool)
    res = [(fm(smooth_pool(smooth_pool(s[:n], H, l, pool), B, l, pool)).mean(), l) for l in lams]
    best = max(res); print(f"pool {q:.2f} of fold: best lam {best[1]} -> {best[0]:.5f}   " + "  ".join(f"{l}:{v:.5f}" for v, l in res), flush=True)
