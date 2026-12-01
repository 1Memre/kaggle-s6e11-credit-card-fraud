"""29 Nov: LR meta-blender on [combo stack, sameer2, gstack, gcv, Wall] (nested on our folds), vs the v76 fixed weights; full recipe (smoothing+zones)."""
import numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
exec(open("src/cmp_73_74.py").read().split("S = lgr(")[0])
SA = lgr(np.load("oof/stack_combo_all_oof.npy"))
P76 = .85 * lgr(.4 * SA + .1 * C["sam2"] + .5 * C["gcv"]) + .15 * C["wall"]; ref = fm(zf(rec(P76))); print("v76a", ref.mean().round(6), flush=True)
X = np.column_stack([SA, C["sam2"], C["g12"], C["gcv"], C["wall"]])
for Cc in [1e-4, 1e-3, 1e-2, 1]:
    o = np.zeros(n); W = []
    for a, b in F:
        m = LogisticRegression(C=Cc, max_iter=3000).fit(X[a], y[a]); o[b] = m.decision_function(X[b]); W.append(m.coef_[0] / m.coef_[0].sum())
    r_ = fm(zf(rec(o))); print(f"meta C={Cc}: {(r_.mean()-ref.mean())*1e5:+.2f} ({(r_>ref).sum()}/5) mean norm weights {np.round(np.mean(W,0),3)}", flush=True)
