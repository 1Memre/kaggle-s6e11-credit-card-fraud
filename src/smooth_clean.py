"""Is the v22 smoothing gain real? Build a CLEAN stack (drop members whose OOF is not 5-fold clean: Sadam v6 (s_*, q_sadam_*),
Sameer 10-fold GLM (q_sameer_glm10f) and any member flagged by the pair test), then apply the same honest smoothing to it."""
import sys, numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
sys.path.insert(0, "src"); from features import folds
y = pd.read_csv("data/train.csv", usecols=["is_fraud"]).is_fraud.astype(int).values; F = folds(y); n = len(y)
O = pd.read_parquet("cache/stack_O.parquet").astype(np.float64)
raw = pd.read_csv("data/train.csv", dtype=str)
fold = np.zeros(n, int)
for k, (_, b) in enumerate(F): fold[b] = k
def gmean(v, kv):
    g = pd.factorize(pd.Series(kv).astype(str) + "#" + pd.Series(fold).astype(str))[0]; cnt = np.bincount(g); sm = np.bincount(g, weights=v)
    return np.where(cnt[g] > 1, (sm[g] - v) / np.maximum(cnt[g] - 1, 1), v)
ref = O["gpt2"].values; gref = gmean(ref, raw["hours_since_last_txn"].values)
def cv(X, C=0.03):
    oof = np.zeros(n); out = []
    for a, b in F:
        mu, sd = X[a].mean(0), X[a].std(0) + 1e-9; m = LogisticRegression(C=C, max_iter=5000, tol=1e-8).fit((X[a] - mu) / sd, y[a])
        oof[b] = m.decision_function((X[b] - mu) / sd); out.append(roc_auc_score(y[b], oof[b]))
    return np.array(out), oof
leaky = []
for c in O.columns:
    w = O[c].values; j = cv(np.column_stack([ref, gref, w, gmean(w, raw["hours_since_last_txn"].values)]))[0].mean() - cv(np.column_stack([ref, w]))[0].mean()
    if j > 1e-4: leaky.append(c); print(f"leaky {c} {j:+.5f}", flush=True)
clean = [c for c in O.columns if c not in leaky]; print(len(leaky), "leaky,", len(clean), "clean", flush=True)
fa, s_all = cv(O.values); fc, s_cl = cv(O[clean].values)
sm = lambda s: (lambda a: a + 0.1 * (gmean(a, raw["account_balance_usd"].str.split(".").str[0].values) - a))(s + 0.1 * (gmean(s, raw["hours_since_last_txn"].values) - s))
def fm(s): return np.array([roc_auc_score(y[b], s[b]) for _, b in F])
for nm, s in [("all members", s_all), ("clean members", s_cl)]:
    b0, b1 = fm(s), fm(sm(s)); print(f"{nm:14s} stack {b0.mean():.5f} -> smoothed {b1.mean():.5f}  gain {b1.mean() - b0.mean():+.5f} better {sum(b1 > b0)}/5")
pd.Series(leaky).to_csv("cache/leaky_members.csv", index=False)
