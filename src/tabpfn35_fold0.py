"""TabPFN-3.5-fast member on fold 0 only (context = CTX random rows of the train part; raw columns + 24 exact-value TE columns
built in-fold), predicting all 140k val rows. Then: does it add to the clean stack inside fold 0 (inner 5-fold 2nd-stage LR)?"""
import sys, time, numpy as np, pandas as pd, torch
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.linear_model import LogisticRegression
sys.path.insert(0, "src"); from features import *
from tabpfn import TabPFNClassifier
from tabpfn.constants import ModelVersion
opt = dict(a.split("=") for a in sys.argv[1:] if "=" in a); CTX = int(opt.get("ctx", 20000)); EST = int(opt.get("est", 2)); USE_TE = opt.get("te", "1") == "1"
tr, te, y, _ = load(); a, b = folds(y)[0]; rng = np.random.default_rng(0)
X = tr[NUMS + BOOLS].astype(float).copy()
for c in CAT_STR: X[c] = pd.Categorical(tr[c]).codes
if USE_TE:   # in-fold exact-value TE for the 6 float columns (fit on train part a only)
    prior = y[a].mean()
    for c in ["amount_usd", "hours_since_last_txn", "distance_from_home_km", "account_balance_usd", "velocity_score", "merchant_risk_score"]:
        k = pd.factorize(tr[c])[0]; s = np.bincount(k[a], weights=y[a], minlength=k.max() + 1); n_ = np.bincount(k[a], minlength=k.max() + 1)
        X[c + "_te"] = (s[k] + prior * 100) / (n_[k] + 100)
        # context rows must not see their own label: leave-one-out for rows in a
        isA = np.zeros(len(tr), bool); isA[a] = True
        X.loc[isA, c + "_te"] = ((s[k] - y)[isA] + prior * 100) / ((n_[k] - 1)[isA] + 100)
cat_idx = [X.columns.get_loc(c) for c in CAT_STR]
ctx = rng.choice(a, CTX, replace=False)
m = TabPFNClassifier.create_default_for_version(ModelVersion("v3.5-fast"), device="mps", n_estimators=EST, ignore_pretraining_limits=True, categorical_features_indices=cat_idx)
m.fit(X.values[ctx], y[ctx]); t0 = time.time(); p = np.zeros(len(b))
for i in range(0, len(b), 1000):
    p[i:i + 1000] = m.predict_proba(X.values[b[i:i + 1000]])[:, 1]
    if i % 20000 == 0: print(f"{i}/{len(b)} {time.time()-t0:.0f}s AUC so far {roc_auc_score(y[b[:i+1000]], p[:i+1000]):.5f}", flush=True)
np.save(f"cache/tabpfn35_fold0_ctx{CTX}_te{int(USE_TE)}.npy", p); print(f"fold0 TabPFN-3.5 AUC {roc_auc_score(y[b], p):.5f}", flush=True)
s = np.load("cache/s_clean_oof.npy")[b]; yb = y[b]; lg = np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6)))
print("corr with clean stack", round(np.corrcoef(s, lg)[0, 1], 4))
def inner(Z):
    o = np.zeros(len(b))
    for ia, ib in StratifiedKFold(5, shuffle=True, random_state=1).split(Z, yb):
        mu, sd = Z[ia].mean(0), Z[ia].std(0) + 1e-9; o[ib] = LogisticRegression(C=1.0, max_iter=2000).fit((Z[ia] - mu) / sd, yb[ia]).decision_function((Z[ib] - mu) / sd)
    return roc_auc_score(yb, o)
r0, r1 = inner(s[:, None]), inner(np.column_stack([s, lg])); print(f"fold0 clean stack {r0:.5f} -> +TabPFN-3.5 {r1:.5f} ({(r1-r0)*1e5:+.1f}e-5)")
