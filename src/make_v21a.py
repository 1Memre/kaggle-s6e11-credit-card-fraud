"""v21a = v18a with label-free neighbour smoothing on exact hours_since_last_txn (lam 0.1, k 1).
Test: groups formed among test rows only (no labels involved). Honest nested CV of the method: 0.95279 vs v18a 0.95271 (4/5 folds)."""
import sys, numpy as np, pandas as pd
from scipy.stats import rankdata, spearmanr
lg = lambda r: np.log(r / (1 - r)); L = lambda v: lg((rankdata(v) - 0.5) / len(v))
v18 = pd.read_csv("subs/v18a.csv"); te = pd.read_csv("data/test.csv", dtype=str)
assert (v18.id.astype(str).values == te.id.values).all()
s = L(v18.is_fraud.values); g = pd.factorize(te["hours_since_last_txn"])[0]; cnt = np.bincount(g); sm = np.bincount(g, weights=s)
mean_ex = np.where(cnt[g] > 1, (sm[g] - s) / np.maximum(cnt[g] - 1, 1), s)
s2 = s + 0.1 * (cnt[g] - 1) / (cnt[g] - 1 + 1) * (mean_ex - s)
print("test group size median", np.median(cnt[g]), "| rank corr v21a vs v18a", round(spearmanr(s, s2).correlation, 6))
pd.DataFrame({"id": v18.id, "is_fraud": 1 / (1 + np.exp(-s2))}).to_csv("subs/v21a.csv", index=False)
