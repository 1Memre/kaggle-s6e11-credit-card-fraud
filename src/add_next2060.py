"""next2060 (Takehiro Yasuda) bank: glmboost, glmboost_pair, realmlp (no public inputs, same folds). Leak test + add to full/clean stack (+busya Z)."""
import sys, numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
sys.path.insert(0, "src"); from features import folds
y = pd.read_csv("data/train.csv", usecols=["is_fraud"]).is_fraud.astype(int).values; F = folds(y); n = len(y)
fm = lambda s: np.array([roc_auc_score(y[b], s[b]) for _, b in F])
lg = lambda p: np.log(np.clip(p, 1e-7, 1 - 1e-7) / (1 - np.clip(p, 1e-7, 1 - 1e-7)))
O = pd.read_parquet("cache/stack_O.parquet").astype(np.float64)
raw = pd.read_csv("data/train.csv", usecols=["hours_since_last_txn"], dtype=str).hours_since_last_txn.values
fold = np.zeros(n, int)
for k, (_, b) in enumerate(F): fold[b] = k
g = pd.factorize(pd.Series(raw) + "#" + pd.Series(fold).astype(str))[0]; c = np.bincount(g)
def cv(X, C=0.03):
    oof = np.zeros(n)
    for a, b in F:
        mu, sd = X[a].mean(0), X[a].std(0) + 1e-9; oof[b] = LogisticRegression(C=C, max_iter=5000, tol=1e-8).fit((X[a] - mu) / sd, y[a]).decision_function((X[b] - mu) / sd)
    return fm(oof)
new = {}
nx = pd.read_csv("ext/next2060/oof.csv"); assert (nx.id.values == pd.read_csv("data/train.csv", usecols=["id"]).id.values).all(); print("fold match", (nx.fold.values == fold).mean())
for i in ["glmboost", "glmboost_pair", "realmlp"]:
    o = nx[i].values; w = lg(o) if o.min() >= 0 and o.max() <= 1 else o; new[i] = w
    sm = np.bincount(g, weights=w); gm = np.where(c[g] > 1, (sm[g] - w) / np.maximum(c[g] - 1, 1), w)
    l0 = cv(np.column_stack([O["gpt2"].values, w])).mean(); l1 = cv(np.column_stack([O["gpt2"].values, w, gm])).mean()
    print(f"{i}: OOF {roc_auc_score(y, w):.5f} folds {fm(w).round(4)}  max corr {O.corrwith(pd.Series(w)).max():.4f}  leak jump {(l1-l0)*1e5:+.1f}e-5", flush=True)
leaky = pd.read_csv("cache/leaky_members.csv").iloc[:, 0].tolist(); clean = [k for k in O.columns if k not in leaky]
W = np.column_stack(list(new.values()))
for nm, cols in [("full", list(O.columns)), ("clean", clean)]:
    b0 = cv(O[cols].values); b1 = cv(np.column_stack([O[cols].values, W]))
    print(f"{nm:5s} {b0.mean():.5f} -> +next2060 {b1.mean():.5f} ({(b1.mean()-b0.mean())*1e5:+.1f}e-5, {sum(b1 > b0)}/5)", flush=True)
Z = np.load("cache/busya_Z_oof.npy")
b0 = cv(np.column_stack([O[clean].values, Z])); b1 = cv(np.column_stack([O[clean].values, Z, W]))
print(f"clean+busya {b0.mean():.5f} -> +next2060 {b1.mean():.5f} ({(b1.mean()-b0.mean())*1e5:+.1f}e-5, {sum(b1 > b0)}/5)", flush=True)
