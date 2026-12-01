"""New public member: mikhailnaumov 'Credit Card Fraud | XGB' (XGB2_12, same folds). Check folds/leak, then add to the wide stack
(full 176 members and clean 167) with the same L2 LR (C=0.03, standardized logits)."""
import sys, numpy as np, pandas as pd
from scipy.stats import rankdata
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
sys.path.insert(0, "src"); from features import folds
y = pd.read_csv("data/train.csv", usecols=["is_fraud"]).is_fraud.astype(int).values; F = folds(y); n = len(y)
o = np.load("ext/naumov/XGB2_12_oof.npy"); t = np.load("ext/naumov/XGB2_12_test.npy")
fm = lambda s: np.array([roc_auc_score(y[b], s[b]) for _, b in F])
print("naumov OOF", round(roc_auc_score(y, o), 5), "per-fold", fm(o).round(5), " test range", t.min().round(4), t.max().round(4), "oof mean", o.mean().round(4), "test mean", t.mean().round(4))
lg = lambda p: np.log(np.clip(p, 1e-7, 1 - 1e-7) / (1 - np.clip(p, 1e-7, 1 - 1e-7)))
O = pd.read_parquet("cache/stack_O.parquet").astype(np.float64)
print("max corr with existing members:", O.corrwith(pd.Series(lg(o))).sort_values(ascending=False).head(4).round(4).to_dict())
# leak check (same idea as smooth_clean): does a same-fold group mean of this member add a fake gain?
raw = pd.read_csv("data/train.csv", usecols=["hours_since_last_txn"], dtype=str).hours_since_last_txn.values
fold = np.zeros(n, int)
for k, (_, b) in enumerate(F): fold[b] = k
g = pd.factorize(pd.Series(raw) + "#" + pd.Series(fold).astype(str))[0]; c = np.bincount(g); w = lg(o); sm = np.bincount(g, weights=w)
gm = np.where(c[g] > 1, (sm[g] - w) / np.maximum(c[g] - 1, 1), w)
def cv(X, C=0.03):
    oof = np.zeros(n)
    for a, b in F:
        mu, sd = X[a].mean(0), X[a].std(0) + 1e-9; oof[b] = LogisticRegression(C=C, max_iter=5000, tol=1e-8).fit((X[a] - mu) / sd, y[a]).decision_function((X[b] - mu) / sd)
    return fm(oof)
ref = O["gpt2"].values
print(f"leak test: [gpt2, member] {cv(np.column_stack([ref, w])).mean():.5f}  +groupmean {cv(np.column_stack([ref, w, gm])).mean():.5f}  (jump >1e-4 = leaky)", flush=True)
leaky = pd.read_csv("cache/leaky_members.csv").iloc[:, 0].tolist(); clean = [k for k in O.columns if k not in leaky]
for nm, cols in [("full", list(O.columns)), ("clean", clean)]:
    b0 = cv(O[cols].values); b1 = cv(np.column_stack([O[cols].values, w]))
    print(f"{nm:5s} stack {b0.mean():.5f} -> +naumov {b1.mean():.5f}  ({(b1.mean()-b0.mean())*1e5:+.1f}e-5, better {sum(b1 > b0)}/5)", flush=True)
