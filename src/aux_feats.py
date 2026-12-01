"""Idea (S6E10 29th place): label-free auxiliary features. For each target column c, predict c from all other columns with a small
LightGBM on train+test (5-fold over all rows, labels never used); feature = residual (actual - predicted) and |residual|.
A/B on the pair_te.py harness (plain 4-leaf LGBM + te3 TE): base vs +aux. Cache: cache/aux_feats.parquet. Usage: python src/aux_feats.py [--save]"""
import sys, os, time, numpy as np, pandas as pd, lightgbm as lgb
from sklearn.model_selection import KFold
sys.path.insert(0, "src"); from features import *
tr, te, y, _ = load(); n = len(tr)
cols = [c for c in tr.columns if c != "id"]
full = pd.concat([tr[cols], te[cols]], ignore_index=True)
X = full[NUMS + BOOLS].astype(float).copy()
for c in CAT_STR: X[c] = pd.Categorical(full[c]).codes
TARGETS = NUMS + ["merchant_category", "auth_method"]
if os.path.exists("cache/aux_feats.parquet"): A = pd.read_parquet("cache/aux_feats.parquet")
else:
    A = pd.DataFrame(index=X.index); t0 = time.time()
    for c in TARGETS:
        cat = c in CAT_STR; Xc = X.drop(columns=[c]); yc = X[c].values; p = np.zeros(len(X)) if not cat else np.zeros(len(X))
        for a, b in KFold(5, shuffle=True, random_state=0).split(Xc):
            if cat:
                m = lgb.LGBMClassifier(n_estimators=150, learning_rate=0.1, num_leaves=31, verbose=-1, n_jobs=4).fit(Xc.iloc[a], yc[a])
                pr = m.predict_proba(Xc.iloc[b]); p[b] = pr[np.arange(len(b)), np.searchsorted(m.classes_, yc[b])]
            else:
                m = lgb.LGBMRegressor(n_estimators=150, learning_rate=0.1, num_leaves=31, verbose=-1, n_jobs=4).fit(Xc.iloc[a], yc[a]); p[b] = yc[b] - m.predict(Xc.iloc[b])
        if cat: A[f"aux_lp_{c}"] = np.log(np.clip(p, 1e-6, 1))
        else: A[f"aux_res_{c}"] = p; A[f"aux_abs_{c}"] = np.abs(p)
        print(f"aux {c} done ({time.time()-t0:.0f}s)", flush=True)
    A.astype(np.float32).to_parquet("cache/aux_feats.parquet")
print(A.shape)
