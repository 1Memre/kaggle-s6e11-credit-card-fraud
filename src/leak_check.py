"""Leak check: a member whose OOF carries label information the others lack agrees LESS with the consensus on OOF
than on test. For each member: rank-corr with the leave-one-out consensus on OOF vs on test (same-size samples)."""
import numpy as np, pandas as pd
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score
O = pd.read_parquet("cache/stack_O.parquet"); T = pd.read_parquet("cache/stack_T.parquet")
y = pd.read_csv("data/train.csv", usecols=["is_fraud"]).is_fraud.astype(int).values
rs = np.random.RandomState(0); io = rs.choice(len(O), 250000, replace=False); it = rs.choice(len(T), 250000, replace=False)
def ranks(D, idx): return pd.DataFrame({c: rankdata(D[c].values[idx]) / len(idx) for c in D.columns})
Ro, Rt = ranks(O, io), ranks(T, it)
so, st = Ro.sum(1), Rt.sum(1); n = Ro.shape[1]
rows = []
for c in O.columns:
    co = np.corrcoef(Ro[c], (so - Ro[c]) / (n - 1))[0, 1]; ct = np.corrcoef(Rt[c], (st - Rt[c]) / (n - 1))[0, 1]
    rows.append((c, roc_auc_score(y, O[c]), co, ct, ct - co))
R = pd.DataFrame(rows, columns=["member", "oof_auc", "corr_oof", "corr_test", "gap"]).sort_values("gap", ascending=False)
print("median gap", round(R.gap.median(), 5), "| sd", round(R.gap.std(), 5))
print(R.head(15).round(5).to_string(index=False)); print("..."); print(R.tail(5).round(5).to_string(index=False))
R.to_csv("cache/leak_check.csv", index=False)
