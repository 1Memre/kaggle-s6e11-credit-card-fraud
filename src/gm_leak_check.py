"""Which members leak through group means? For each member c: AUC of its same-fold group mean (exact hours) vs its own OOF AUC.
An honest OOF member's neighbour mean should be a weak, smoothed version (AUC well below the member); a member whose OOF carries a bit of
each row's own label turns into a neighbour-label TE and its group-mean AUC jumps."""
import sys, numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score
sys.path.insert(0, "src"); from features import folds
y = pd.read_csv("data/train.csv", usecols=["is_fraud"]).is_fraud.astype(int).values; F = folds(y); n = len(y)
O = pd.read_parquet("cache/stack_O.parquet").astype(np.float64)
h = pd.read_csv("data/train.csv", dtype=str, usecols=["hours_since_last_txn"]).hours_since_last_txn.values
fold = np.zeros(n, int)
for k, (_, b) in enumerate(F): fold[b] = k
g = pd.factorize(pd.Series(h) + "#" + pd.Series(fold).astype(str))[0]; cnt = np.bincount(g)
rows = []
for c in O.columns:
    v = O[c].values; sm = np.bincount(g, weights=v); gm = np.where(cnt[g] > 1, (sm[g] - v) / np.maximum(cnt[g] - 1, 1), v)
    rows.append((roc_auc_score(y, gm), roc_auc_score(y, v), c))
rows.sort(reverse=True)
print("group-mean AUC | own AUC | member")
for r in rows[:15]: print(f"{r[0]:.4f} | {r[1]:.4f} | {r[2]}")
print("...\nlowest:"); [print(f"{r[0]:.4f} | {r[1]:.4f} | {r[2]}") for r in rows[-5:]]
y_te = np.bincount(g, weights=y); gm_y = np.where(cnt[g] > 1, (y_te[g] - y) / np.maximum(cnt[g] - 1, 1), 0.0167)
print(f"reference: same-fold neighbour LABEL mean AUC = {roc_auc_score(y, gm_y):.4f}")
