"""Evaluate two-stage variants (+ region averages) in the v84a mix (smoothing card_age|channel lam), vs v84a (q0.7 C0.03 lam0.1). Nested over all configs."""
import glob, numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score
exec(open("src/cmp_73_74.py").read().split("S = lgr(")[0])
kv = (raw.card_age_months.astype(str) + "|" + raw.channel.astype(str)).values
def mixo(stk, lam):
    p = rec(.85 * lgr(.4 * lgr(stk) + .1 * C["sam2"] + .5 * C["gcv"]) + .15 * C["wall"])
    if lam: p = smooth(p, kv, lam)
    return zf(p)
V = {p.split("/")[-1][:-4]: np.load(p) for p in sorted(glob.glob("cache/ts/q*.npy"))}



ref = fm(mixo(V["q0.7_C0.03"], .1)); print("v84a CV", ref.mean(), flush=True)
keys, R = [], []
for k_, s in V.items():
    for lam in [.1, .2]:
        r = fm(mixo(s, lam)); keys.append((k_, lam)); R.append(r)
        print(f"{k_} lam{lam}: {(r.mean()-ref.mean())*1e5:+.2f} ({(r>ref).sum()}/5) {np.round((r-ref)*1e5,1)}", flush=True)
R = np.array(R); d = []
for k in range(5):
    o = [j for j in range(5) if j != k]; i = int(np.argmax(R[:, o].mean(1))); d.append(R[i, k] - ref[k]); print("fold", k, keys[i])
d = np.array(d) * 1e5; print(f"NESTED vs v84a {d.mean():+.2f} ({(d>0).sum()}/5) {np.round(d,1)}")
