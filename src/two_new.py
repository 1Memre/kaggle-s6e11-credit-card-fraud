"""CV ideas on the v32 stack (233 members, C=0.03):
(1) member DISAGREEMENT features: per-row std / max-min / top-quartile mean of standardized member logits;
(2) nested label TE of exact-duplicate keys (hours, balance int part, distance, amount) as stacker features:
    for outer fold k, training rows get TE from inner 4-fold split of the other folds, fold-k rows get TE from all other folds."""
import numpy as np, pandas as pd
src = open("src/make_v32.py").read().split("oof = np.zeros(n)")[0]; exec(src)
tr = pd.read_csv("data/train.csv", dtype=str)
keys = {"hours": tr.hours_since_last_txn.values, "bal": tr.account_balance_usd.str.split(".").str[0].values,
        "dist": tr.distance_from_home_km.values, "amt": tr.amount_usd.values}
X0 = O.values
def cvX(Xf, C=0.03):
    oof = np.zeros(n)
    for k, (a, b) in enumerate(F):
        X = Xf(k, a, b); mu, sd = X[a].mean(0), X[a].std(0) + 1e-9
        oof[b] = LogisticRegression(C=C, max_iter=5000, tol=1e-8).fit((X[a] - mu) / sd, y[a]).decision_function((X[b] - mu) / sd)
    return fm(oof)
base = cvX(lambda k, a, b: X0); print(f"base stack {base.mean():.6f}", flush=True)
Z = (X0 - X0.mean(0)) / X0.std(0)
dis = np.column_stack([Z.std(1), Z.max(1) - Z.min(1), np.sort(Z, 1)[:, -50:].mean(1) - np.sort(Z, 1)[:, :50].mean(1)])
r1 = cvX(lambda k, a, b: np.column_stack([X0, dis])); print(f"(1) +disagreement {r1.mean():.6f}  {(r1.mean()-base.mean())*1e5:+.2f}e-5 ({(r1>base).sum()}/5)", flush=True)
pr = y.mean()
def te(key, fit_idx, app_idx, m=20):
    g, u = pd.factorize(key); s = np.bincount(g[fit_idx], weights=y[fit_idx], minlength=len(u)); c = np.bincount(g[fit_idx], minlength=len(u))
    v = (s + m * pr) / (c + m); return np.log(v[g[app_idx]] / (1 - v[g[app_idx]]))
def te_feats(k, a, b):
    out = np.zeros((n, len(keys)))
    for j, kv in enumerate(keys.values()):
        out[b, j] = te(kv, a, b)
        inner = np.array_split(np.random.RandomState(k).permutation(a), 5)
        for part in inner:
            fit = np.setdiff1d(a, part); out[part, j] = te(kv, fit, part)
    return out
cache = {}
def X2(k, a, b):
    if k not in cache: cache[k] = te_feats(k, a, b)
    return np.column_stack([X0, cache[k]])
r2 = cvX(X2); print(f"(2) +nested key-TE {r2.mean():.6f}  {(r2.mean()-base.mean())*1e5:+.2f}e-5 ({(r2>base).sum()}/5)", flush=True)
r3 = cvX(lambda k, a, b: np.column_stack([X2(k, a, b), dis])); print(f"(1+2) {r3.mean():.6f}  {(r3.mean()-base.mean())*1e5:+.2f}e-5 ({(r3>base).sum()}/5)", flush=True)
