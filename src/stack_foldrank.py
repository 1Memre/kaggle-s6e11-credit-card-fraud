"""Logistic stack where every member's OOF is rank-normalized WITHIN each fold (removes fold-to-fold calibration noise),
and test is rank-normalized over the test set; both mapped through logit. Same nested folds as v6.
Usage: python src/stack_foldrank.py [C=0.01] [mode=foldrank|pooled_qmap]"""
import sys, numpy as np, pandas as pd
from scipy.stats import rankdata
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
sys.path.insert(0, "src"); from features import folds
opt = dict(a.split("=") for a in sys.argv[1:] if "=" in a); C = float(opt.get("C", 0.01)); mode = opt.get("mode", "foldrank")
O = pd.read_parquet("cache/stack_O.parquet"); T = pd.read_parquet("cache/stack_T.parquet")
y = pd.read_csv("data/train.csv", usecols=["is_fraud"]).is_fraud.astype(int).values; F = folds(y)
lg = lambda r: np.log(r / (1 - r))
if mode == "foldrank":
    Z = np.zeros(O.shape, np.float64)
    for _, b in F:
        for j, c in enumerate(O.columns): Z[b, j] = lg((rankdata(O[c].values[b]) - 0.5) / len(b))
    O = pd.DataFrame(Z, columns=O.columns)
    T = pd.DataFrame({c: lg((rankdata(T[c].values) - 0.5) / len(T)) for c in T.columns})
fa, oof = [], np.zeros(len(y))
for a, b in F:
    mu, sd = O.iloc[a].mean(), O.iloc[a].std()
    m = LogisticRegression(C=C, max_iter=5000, tol=1e-8).fit((O.iloc[a] - mu) / sd, y[a])
    oof[b] = m.decision_function((O.iloc[b] - mu) / sd); fa.append(roc_auc_score(y[b], oof[b]))
print(f"[{mode} C={C}] per-fold {np.round(fa,5).tolist()} fold-mean {np.mean(fa):.5f}")
mu, sd = O.mean(), O.std(); full = LogisticRegression(C=C, max_iter=5000, tol=1e-8).fit((O - mu) / sd, y)
w = pd.Series(full.coef_[0], index=O.columns).sort_values(ascending=False); print("top weights:", w.head(6).round(3).to_dict())
pt = full.predict_proba((T - mu) / sd)[:, 1]
pd.DataFrame({"id": pd.read_csv("data/test.csv", usecols=["id"]).id, "is_fraud": pt}).to_csv(f"subs/stack_{mode}_C{C}.csv", index=False)
np.save(f"oof/stack_{mode}_C{C}_oof.npy", oof)
