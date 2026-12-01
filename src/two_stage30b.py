"""30 Nov out-of-box: TWO-STAGE stack. Stage-2 LR (301 members) fit only on top-q region of stage-1 (combo 'all' stack) on 4 folds,
re-orders that region in held-out fold; plugged into the v76a mix (fixed weights). Nested over (q, gamma)."""
import os, numpy as np, pandas as pd
src = open("src/combo_all.py").read().split("for tag, cols_ in")[0]
if not os.path.exists("cache/O_all.npy"):
    exec(src); np.save("cache/O_all.npy", O.values.astype(np.float32)); np.save("cache/T_all.npy", T.values.astype(np.float32))
X = np.load("cache/O_all.npy").astype(np.float64); print("X", X.shape, flush=True)
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
exec(open("src/cmp_73_74.py").read().split("S = lgr(")[0])
SA = lgr(np.load("oof/stack_combo_all_oof.npy")); S1 = np.load("oof/stack_combo_all_oof.npy"); S1 = np.log(S1/(1-S1)) if S1.max() <= 1 else S1
def mix(stk): return zf(rec(.85 * lgr(.4 * lgr(stk) + .1 * C["sam2"] + .5 * C["gcv"]) + .15 * C["wall"]))
base = fm(mix(S1)); print("v76a CV", base.mean(), flush=True)
QS = [.3, .5, .7]; GS = [0, .5, 1.]
R = {}
for q in QS:
    L2 = np.full(n, np.nan); thr_ = {}
    for k, (a, b) in enumerate(F):
        t = np.quantile(S1[a], q); ta = a[S1[a] >= t]; tb = b[S1[b] >= t]
        mu, sd = X[ta].mean(0), X[ta].std(0) + 1e-9
        m = LogisticRegression(C=0.03, max_iter=3000, tol=1e-6).fit((X[ta] - mu) / sd, y[ta])
        L2[tb] = m.decision_function((X[tb] - mu) / sd)
        # align scale on train-top rows: regress stage1 on stage2
        l2a = m.decision_function((X[ta] - mu) / sd); A_ = np.polyfit(l2a, S1[ta], 1); L2[tb] = np.polyval(A_, L2[tb])
        print(f"q{q} fold{k}: top-rows train {len(ta)} pos {y[ta].sum()} | held {len(tb)} pos {y[tb].sum()}", flush=True)
    top = ~np.isnan(L2)
    for gm in GS:
        s = S1.copy(); s[top] = (1 - gm) * S1[top] + gm * L2[top]
        R[(q, gm)] = fm(mix(s)); print(f"q{q} g{gm}: {(R[(q,gm)].mean()-base.mean())*1e5:+.2f} ({(R[(q,gm)]>base).sum()}/5) {np.round((R[(q,gm)]-base)*1e5,1)}", flush=True)
keys = list(R); A = np.array([R[k_] for k_ in keys]); d = []
for k in range(5):
    o = [j for j in range(5) if j != k]; i = int(np.argmax(A[:, o].mean(1))); d.append(A[i, k] - base[k]); print("fold", k, "picks", keys[i])
d = np.array(d) * 1e5; print(f"NESTED {d.mean():+.2f} ({(d>0).sum()}/5) {np.round(d,1)}")
# variant: full stack refit excluding zone rows from LR training
L3 = np.zeros(n)
for k, (a, b) in enumerate(F):
    ta = a[~ze[a]]; mu, sd = X[ta].mean(0), X[ta].std(0) + 1e-9
    L3[b] = LogisticRegression(C=0.03, max_iter=3000, tol=1e-6).fit((X[ta] - mu) / sd, y[ta]).decision_function((X[b] - mu) / sd)
r = fm(mix(L3)); print(f"no-zone stack: {(r.mean()-base.mean())*1e5:+.2f} ({(r>base).sum()}/5) {np.round((r-base)*1e5,1)}", flush=True)
