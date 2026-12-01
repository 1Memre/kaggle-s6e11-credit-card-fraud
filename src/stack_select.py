"""Nested greedy forward selection of stack members (S6E2-winner style: keep a small subset, combine linearly).
For each outer fold: standardize on the 4 training folds, greedily add the member (from a pool of POOL candidates ranked by
|LR weight|) that most raises in-sample AUC of a ridge fit, stop when the gain < TOL; then fit a logistic stack (C) on the chosen
members and score the held-out fold. Prints per-fold AUC vs the full 126-member stack and the members chosen."""
import sys, time, numpy as np, pandas as pd
from scipy.stats import rankdata
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
sys.path.insert(0, "src"); from features import folds
opt = dict(a.split("=") for a in sys.argv[1:] if "=" in a)
POOL, MAXK, TOL, C, ALPHA = int(opt.get("POOL", 50)), int(opt.get("MAXK", 30)), float(opt.get("TOL", 5e-6)), float(opt.get("C", 0.01)), float(opt.get("ALPHA", 10.0))
O = pd.read_parquet("cache/stack_O.parquet"); T = pd.read_parquet("cache/stack_T.parquet")
y = pd.read_csv("data/train.csv", usecols=["is_fraud"]).is_fraud.astype(int).values; F = folds(y)
def fast_auc(yy, s):
    r = rankdata(s); n1 = yy.sum(); return (r[yy == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * (len(yy) - n1))
cols = np.array(O.columns); t0 = time.time(); res, chosen_all = [], []
for k, (a, b) in enumerate(F):
    mu, sd = O.iloc[a].mean(), O.iloc[a].std()
    Za = ((O.iloc[a] - mu) / sd).values; Zb = ((O.iloc[b] - mu) / sd).values; ya = y[a]
    w0 = LogisticRegression(C=C, max_iter=3000).fit(Za, ya).coef_[0]
    pool = list(np.argsort(-np.abs(w0))[:POOL])
    G = Za.T @ Za; c = Za.T @ (ya - ya.mean())
    S, best = [], 0.0
    while len(S) < MAXK:
        scores = []
        for j in pool:
            if j in S: continue
            idx = S + [j]; w = np.linalg.solve(G[np.ix_(idx, idx)] + ALPHA * np.eye(len(idx)), c[idx])
            scores.append((fast_auc(ya, Za[:, idx] @ w), j))
        s, j = max(scores)
        if s - best < TOL: break
        S.append(j); best = s
    m = LogisticRegression(C=C, max_iter=3000, tol=1e-8).fit(Za[:, S], ya)
    sel = roc_auc_score(y[b], m.decision_function(Zb[:, S]))
    full = roc_auc_score(y[b], LogisticRegression(C=C, max_iter=3000, tol=1e-8).fit(Za, ya).decision_function(Zb))
    res.append((sel, full)); chosen_all.append(list(cols[S]))
    print(f"fold {k}: {len(S)} members  selected {sel:.5f}  vs all-126 {full:.5f}  ({time.time() - t0:.0f}s)", flush=True)
r = np.array(res)
print(f"fold-mean selected {r[:, 0].mean():.5f} | all-126 {r[:, 1].mean():.5f} | better on {int((r[:, 0] > r[:, 1]).sum())}/5 folds")
from collections import Counter
cnt = Counter(m for c in chosen_all for m in c); print("chosen in >=3 folds:", [m for m, n in cnt.most_common() if n >= 3])
