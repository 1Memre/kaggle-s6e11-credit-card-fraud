"""Honest group-mean stack: drop group-mean features of members whose OOF is not 5-fold-clean (10-fold / other-fold members leak
neighbour labels through group means). Leaky = pair-test jump > 1e-4 vs gpt2 (src/gm_debug.py idea), screened over top-K members."""
import sys, numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
sys.path.insert(0, "src"); from features import folds
y = pd.read_csv("data/train.csv", usecols=["is_fraud"]).is_fraud.astype(int).values; F = folds(y); n = len(y)
O = pd.read_parquet("cache/stack_O.parquet").astype(np.float64); T = pd.read_parquet("cache/stack_T.parquet").astype(np.float64)
raw = pd.concat([pd.read_csv("data/train.csv", dtype=str), pd.read_csv("data/test.csv", dtype=str)], ignore_index=True)
fold = np.zeros(n, int)
for k, (_, b) in enumerate(F): fold[b] = k
KEYS = {"h": raw["hours_since_last_txn"].values, "b": raw["account_balance_usd"].str.split(".").str[0].values}
def gmean(v, kv, grp):
    g = pd.factorize(pd.Series(kv).astype(str) + "#" + pd.Series(grp).astype(str))[0]; cnt = np.bincount(g); sm = np.bincount(g, weights=v)
    return np.where(cnt[g] > 1, (sm[g] - v) / np.maximum(cnt[g] - 1, 1), v)
def cv(X, C=0.03):
    oof = np.zeros(n); out = []
    for a, b in F:
        mu, sd = X[a].mean(0), X[a].std(0) + 1e-9; m = LogisticRegression(C=C, max_iter=5000, tol=1e-8).fit((X[a] - mu) / sd, y[a])
        oof[b] = m.decision_function((X[b] - mu) / sd); out.append(roc_auc_score(y[b], oof[b]))
    return np.array(out), oof
auc = {c: roc_auc_score(y, O[c]) for c in O.columns}; top = sorted(auc, key=auc.get, reverse=True)[:40]
ref = O["gpt2"].values; gref = gmean(ref, KEYS["h"][:n], fold); clean = []
for c in top:
    w = O[c].values; j = cv(np.column_stack([ref, gref, w, gmean(w, KEYS["h"][:n], fold)]))[0].mean() - cv(np.column_stack([ref, w]))[0].mean()
    (clean if j < 1e-4 else print(f"leaky: {c} jump {j:+.5f}") or [None]).append(c) if j < 1e-4 else None
print(len(clean), "clean members for group means")
X0 = O.values; f0, o0 = cv(X0); print(f"base stack {f0.mean():.5f}", flush=True)
extraO = [gmean(O[c].values, KEYS[k][:n], fold) for k in KEYS for c in clean[:20]]
extraT = [gmean(T[c].values, KEYS[k][n:], np.zeros(len(T), int)) for k in KEYS for c in clean[:20]]
X1 = np.column_stack([X0] + extraO); f1, o1 = cv(X1); print(f"+ clean group means ({len(extraO)}) {f1.mean():.5f} better {sum(f1 > f0)}/5 {f1.round(5).tolist()}")
mu, sd = X1.mean(0), X1.std(0) + 1e-9; full = LogisticRegression(C=0.03, max_iter=5000, tol=1e-8).fit((X1 - mu) / sd, y)
XT = np.column_stack([T.values] + extraT); np.save("oof/stack_gm2_oof.npy", o1); np.save("oof/stack_gm2_test.npy", full.decision_function((XT - mu) / sd))
