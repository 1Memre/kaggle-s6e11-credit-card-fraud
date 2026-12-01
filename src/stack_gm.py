"""Stack with group-mean features: for the top-M members (by OOF AUC), add the mean of that member's score over rows sharing the
exact hours_since_last_txn value / the integer part of account_balance_usd. CV: group means within the same fold (honest);
test: within test rows. L2 logistic stack, same folds. Usage: python src/stack_gm.py [M=20] [C=0.03]"""
import sys, numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
sys.path.insert(0, "src"); from features import folds
opt = dict(a.split("=") for a in sys.argv[1:] if "=" in a); M = int(opt.get("M", 20)); C = float(opt.get("C", 0.03))
y = pd.read_csv("data/train.csv", usecols=["is_fraud"]).is_fraud.astype(int).values; F = folds(y); n = len(y)
O = pd.read_parquet("cache/stack_O.parquet").astype(np.float64); T = pd.read_parquet("cache/stack_T.parquet").astype(np.float64)
raw = pd.concat([pd.read_csv("data/train.csv", dtype=str), pd.read_csv("data/test.csv", dtype=str)], ignore_index=True)
fold = np.zeros(n, int)
for k, (_, b) in enumerate(F): fold[b] = k
keys = {"h": raw["hours_since_last_txn"].values, "b": raw["account_balance_usd"].str.split(".").str[0].values}
auc = {c: roc_auc_score(y, O[c]) for c in O.columns}; top = sorted(auc, key=auc.get, reverse=True)[:M]; print("top members:", top[:8], "...")
def gmean(v, kv, grp):
    g = pd.factorize(pd.Series(kv).astype(str) + "#" + pd.Series(grp).astype(str))[0]; cnt = np.bincount(g); sm = np.bincount(g, weights=v)
    return np.where(cnt[g] > 1, (sm[g] - v) / np.maximum(cnt[g] - 1, 1), v)
for kn, kv in keys.items():
    for c in top:
        O[f"gm{kn}_{c}"] = gmean(O[c].values, kv[:n], fold); T[f"gm{kn}_{c}"] = gmean(T[c].values, kv[n:], np.zeros(len(T), int))
def cvstack(cols):
    oof = np.zeros(n); fa = []
    for a, b in F:
        X = O[cols]; mu, sd = X.iloc[a].mean(), X.iloc[a].std()
        m = LogisticRegression(C=C, max_iter=5000, tol=1e-8).fit((X.iloc[a] - mu) / sd, y[a]); oof[b] = m.decision_function((X.iloc[b] - mu) / sd); fa.append(roc_auc_score(y[b], oof[b]))
    return np.array(fa), oof
base_cols = [c for c in O.columns if not c.startswith("gm")]
fb, ob = cvstack(base_cols); print(f"stack base {len(base_cols)} cols: {fb.mean():.5f} {fb.round(5).tolist()}", flush=True)
fg, og = cvstack(list(O.columns)); print(f"stack + group means ({len(O.columns)} cols): {fg.mean():.5f} better {sum(fg > fb)}/5 {fg.round(5).tolist()}", flush=True)
X = O[list(O.columns)]; mu, sd = X.mean(), X.std(); full = LogisticRegression(C=C, max_iter=5000, tol=1e-8).fit((X - mu) / sd, y)
np.save("oof/stack_gm_oof.npy", og); np.save("oof/stack_gm_test.npy", full.decision_function((T[list(O.columns)] - mu) / sd))
