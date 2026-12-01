"""S6E9 17th-place idea (ALTUNOK): the ORIGINAL dataset's label is a noisy recipe (LR beats LGBM on original: 0.943 vs 0.930).
Reverse-engineer the recipe on the 20k original rows (labels of original only -> no leak into train CV), score train rows with it,
and test whether that recipe score adds to the CLEAN stack (honest 2nd-stage LR)."""
import numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_predict, StratifiedKFold
from sklearn.metrics import roc_auc_score
src = open("src/lam_scaling.py").read(); exec(src.split("lams = ")[0])
o = pd.read_csv("data/original.csv"); tr = pd.read_csv("data/train.csv")
num = ["amount_usd", "hours_since_last_txn", "txn_count_last_24h", "distance_from_home_km", "card_age_months", "customer_age", "account_balance_usd",
       "cvv_retry_count", "velocity_score", "time_of_day_hour", "day_of_week", "merchant_risk_score", "prior_disputes"]
def feats(d, edges=None, nb=10):
    X = pd.DataFrame(index=d.index)
    for c in d.columns:
        if c in ("id", "is_fraud"): continue
        if d[c].dtype == bool: X[c] = d[c].astype(float)
        elif c not in num: 
            for v in sorted(o[c].unique()): X[f"{c}={v}"] = (d[c] == v).astype(float)
    for c in num:
        X[c] = d[c].astype(float)
        for q in edges[c]: X[f"{c}>{q}"] = (d[c] > q).astype(float)
    if "time_of_day_hour" in d: 
        for h in range(24): X[f"hour={h}"] = (d.time_of_day_hour == h).astype(float)
    return X
edges = {c: np.unique(np.quantile(o[c], np.linspace(0.1, 0.9, 9))) for c in num}
Xo = feats(o, edges); yo = o.is_fraud.values; mu, sd = Xo.mean(), Xo.std() + 1e-9
for C in (0.03, 0.1, 0.3, 1.0):
    p = cross_val_predict(LogisticRegression(C=C, max_iter=5000), (Xo - mu) / sd, yo, cv=StratifiedKFold(5, shuffle=True, random_state=0), method="decision_function")
    print(f"original binned-LR C={C}: CV AUC {roc_auc_score(yo, p):.4f}", flush=True)
m = LogisticRegression(C=0.1, max_iter=5000).fit((Xo - mu) / sd, yo)
rec = m.decision_function((feats(tr, edges) - mu) / sd); print(f"recipe score on synthetic train: AUC {roc_auc_score(y, rec):.4f}", flush=True)
np.save("cache/recipe_train.npy", rec)
s_cl = np.load("cache/s_clean_oof.npy")
def stage2(extra):
    oof = np.zeros(n)
    for a, b in F:
        Z = np.column_stack([s_cl] + extra); m_, s_ = Z[a].mean(0), Z[a].std(0) + 1e-9
        oof[b] = LogisticRegression(C=1.0, max_iter=2000).fit((Z[a] - m_) / s_, y[a]).decision_function((Z[b] - m_) / s_)
    return fm(oof)
ref = stage2([]); f1 = stage2([rec]); f2 = stage2([rec, rec * s_cl])
print(f"clean ref {ref.mean():.5f}  +recipe {(f1.mean()-ref.mean())*1e5:+.1f}e-5 ({sum(f1>ref)}/5)  +recipe&inter {(f2.mean()-ref.mean())*1e5:+.1f}e-5 ({sum(f2>ref)}/5)")
