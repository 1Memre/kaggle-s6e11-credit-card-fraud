"""Rank-average blend with hill-climbing weights on OOF. Usage: python src/blend.py name1 name2 ..."""
import sys, numpy as np, pandas as pd
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score
y = pd.read_csv("data/train.csv", usecols=["is_fraud"]).is_fraud.astype(int).values
names = sys.argv[1:]
O = {n: rankdata(np.load(f"oof/{n}_oof.npy")) / len(y) for n in names}
T = {n: np.load(f"oof/{n}_test.npy") for n in names}
T = {n: rankdata(v) / len(v) for n, v in T.items()}
for n in names: print(f"{n:12s} OOF AUC {roc_auc_score(y, O[n]):.5f}")
print("corr:\n", pd.DataFrame(O).corr().round(4))
print(f"equal-weight rank avg: {roc_auc_score(y, sum(O.values())/len(O)):.5f}")
# hill climbing (with replacement), step = add one model
best_n = max(names, key=lambda n: roc_auc_score(y, O[n])); w = {n: 0 for n in names}; w[best_n] = 1
cur = O[best_n].copy(); cur_auc = roc_auc_score(y, cur)
for _ in range(30):
    cands = [(roc_auc_score(y, (cur * sum(w.values()) + O[n]) / (sum(w.values()) + 1)), n) for n in names]
    a, n = max(cands)
    if a <= cur_auc + 1e-6: break
    cur = (cur * sum(w.values()) + O[n]) / (sum(w.values()) + 1); w[n] += 1; cur_auc = a
print("hill-climb weights:", w, f"OOF AUC {cur_auc:.5f}")
tot = sum(w.values()); pt = sum(T[n] * w[n] for n in names) / tot
te_id = pd.read_csv("data/test.csv", usecols=["id"]).id
pd.DataFrame({"id": te_id, "is_fraud": pt}).to_csv("subs/blend.csv", index=False)
print("wrote subs/blend.csv")
