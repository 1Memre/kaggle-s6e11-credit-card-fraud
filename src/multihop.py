"""Out-of-box idea (Correct&Smooth / label propagation, Huang et al. 2021): instead of one hop per key (v22), propagate predictions
over the union graph hours-exact + balance-int (same fold) for several iterations, PPR-style:
  s_{t+1} = (1-a) s0 + a * (s_t + cH*mH(s_t) + cB*mB(s_t)) / (1 + cH + cB)  (m = mean of OTHER rows in group, c = their count capped)."""
import numpy as np, pandas as pd
src = open("src/lam_scaling.py").read(); exec(src.split("lams = ")[0])
full = np.ones(n, bool); s0 = s[:n].copy()
v22 = fm(smooth_pool(smooth_pool(s0, H, 0.1, full), B, 0.1, full)).mean(); print(f"v18 {fm(s0).mean():.5f}  v22 {v22:.5f}", flush=True)
def grp(kv):
    g = pd.factorize(pd.Series(kv).astype(str) + "#" + pd.Series(fold).astype(str))[0]; return g, np.bincount(g)
gH, cH = grp(H); gB, cB = grp(B)
def prop(a, T, cap, wB=1.0):
    st = s0.copy(); ch = np.minimum(cH[gH] - 1, cap); cb = np.minimum(cB[gB] - 1, cap) * wB
    for _ in range(T):
        sh = np.bincount(gH, weights=st)[gH] - st; sb = np.bincount(gB, weights=st)[gB] - st
        mh = np.where(cH[gH] > 1, sh / np.maximum(cH[gH] - 1, 1), st); mb = np.where(cB[gB] > 1, sb / np.maximum(cB[gB] - 1, 1), st)
        st = (1 - a) * s0 + a * (st + ch * mh + cb * mb) / (1 + ch + cb)
    return st
for cap in (1, 3, 1000):
    for T in (1, 2, 5, 15):
        r = [(fm(prop(a, T, cap)).mean(), a) for a in (0.1, 0.2, 0.3, 0.5)]
        print(f"cap {cap:4d} T {T:2d}: " + "  ".join(f"a{a}:{(v - v22)*1e5:+5.1f}" for v, a in r), flush=True)
