"""Leak-free re-test of the label-smoothing stacker. The first test used soft targets p = OOF stack prob, but each training row's OOF
came from a stacker that had seen the scored fold's labels (leak). Here, for scored fold k, the soft targets of the training rows come from
an INNER OOF: stackers fit on the training folds only (fold k never used)."""
import sys, numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
sys.path.insert(0, "src"); from features import folds
y = pd.read_csv("data/train.csv", usecols=["is_fraud"]).is_fraud.astype(int).values; F = folds(y); n = len(y)
fm = lambda s: np.array([roc_auc_score(y[b], s[b]) for _, b in F])
Od = pd.read_parquet("cache/stack_O.parquet").astype(np.float64); leaky = pd.read_csv("cache/leaky_members.csv").iloc[:, 0].tolist()
O = Od[[c for c in Od.columns if c not in leaky]].values
fidx = np.zeros(n, int)
for k, (_, b) in enumerate(F): fidx[b] = k
fit = lambda Xa, ya, w=None: LogisticRegression(C=0.03, max_iter=5000, tol=1e-7).fit(Xa, ya, sample_weight=w)
base = np.zeros(n); res = {e: np.zeros(n) for e in (0.1, 0.3, 0.5)}
for k, (a, b) in enumerate(F):
    mu, sd = O[a].mean(0), O[a].std(0) + 1e-9; Za, Zb = (O[a] - mu) / sd, (O[b] - mu) / sd
    base[b] = fit(Za, y[a]).decision_function(Zb)
    pin = np.zeros(len(a))
    for j in [f for f in range(5) if f != k]:
        tr_, te_ = fidx[a] != j, fidx[a] == j; pin[te_] = fit(Za[tr_], y[a][tr_]).predict_proba(Za[te_])[:, 1]
    for e in res:
        t = (1 - e) * y[a] + e * pin
        res[e][b] = fit(np.vstack([Za, Za]), np.r_[np.ones(len(a)), np.zeros(len(a))], np.r_[t, 1 - t]).decision_function(Zb)
    print(f"fold {k} done", flush=True)
B = fm(base); print(f"clean baseline {B.mean():.5f}")
for e, o in res.items():
    r = fm(o); print(f"honest label-smoothing e={e}: {(r.mean()-B.mean())*1e5:+.1f}e-5 ({sum(r > B)}/5) per-fold {np.round((r-B)*1e5,1).tolist()}")
