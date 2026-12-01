"""30 Nov: combine small consistent gains: two-stage stack (top q, gamma 1) + extra smoothing key card_age&channel. Nested over grid."""
import numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
X = np.load("cache/O_all.npy").astype(np.float64)
exec(open("src/cmp_73_74.py").read().split("S = lgr(")[0])
S1 = lgr(np.load("oof/stack_combo_all_oof.npy"))
kv = (raw.card_age_months.astype(str) + "|" + raw.channel.astype(str)).values
def mix(stk, lam):
    p = rec(.85 * lgr(.4 * lgr(stk) + .1 * C["sam2"] + .5 * C["gcv"]) + .15 * C["wall"])
    if lam: p = smooth(p, kv, lam)
    return zf(p)
base = fm(mix(S1, 0)); print("v76a", base.mean(), flush=True)
ST = {0: S1}
for q in [.5, .7]:
    s = S1.copy()
    for a, b in F:
        t = np.quantile(S1[a], q); ta = a[S1[a] >= t]; tb = b[S1[b] >= t]
        mu, sd = X[ta].mean(0), X[ta].std(0) + 1e-9; m = LogisticRegression(C=0.03, max_iter=3000, tol=1e-6).fit((X[ta] - mu) / sd, y[ta])
        A_ = np.polyfit(m.decision_function((X[ta] - mu) / sd), S1[ta], 1); s[tb] = np.polyval(A_, m.decision_function((X[tb] - mu) / sd))
    ST[q] = s; print("built q", q, flush=True)
keys = []; R = []
for q in ST:
    for lam in [0, .1, .2, .3]:
        r = fm(mix(ST[q], lam)); keys.append((q, lam)); R.append(r); print(q, lam, f"{(r.mean()-base.mean())*1e5:+.2f} ({(r>base).sum()}/5) {np.round((r-base)*1e5,1)}", flush=True)
R = np.array(R); d = []
for k in range(5):
    o = [j for j in range(5) if j != k]; i = int(np.argmax(R[:, o].mean(1))); d.append(R[i, k] - base[k]); print("fold", k, keys[i])
d = np.array(d) * 1e5; print(f"NESTED {d.mean():+.2f} ({(d>0).sum()}/5) {np.round(d,1)}")
