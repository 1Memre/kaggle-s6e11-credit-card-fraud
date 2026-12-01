"""Segment-aware logistic stack: the v5/v6 member inputs plus (member x segment) interactions for the top-K members,
so a member's weight can differ between segments. Nested on the same 5 folds; test inputs quantile-mapped (as v6).
Usage: python src/stack_seg.py SEG [K=15] [C=0.01]   SEG: flag | auth | both"""
import sys, numpy as np, pandas as pd
from scipy.stats import rankdata
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
sys.path.insert(0, "src"); from features import folds, load, BOOLS
seg = sys.argv[1]; opt = dict(a.split("=") for a in sys.argv[2:] if "=" in a)
K = int(opt.get("K", 15)); C = float(opt.get("C", 0.01))
O = pd.read_parquet("cache/stack_O.parquet"); T = pd.read_parquet("cache/stack_T.parquet")
for k in T.columns:  # quantile-map test onto OOF scale (v6 fix)
    srt = np.sort(O[k].values); q = (rankdata(T[k]) - 0.5) / len(T); T[k] = np.interp(q * (len(srt) - 1), np.arange(len(srt)), srt)
tr, te, y, _ = load()
def segs(d):
    S = {}
    if seg in ("flag", "both"): S["flag"] = ((d[BOOLS].sum(1) > 0) | (d["cvv_retry_count"] > 0)).astype(float).values
    if seg in ("auth", "both"): S["noauth"] = (d["auth_method"] == "No Authentication").astype(float).values
    return S
Str, Ste = segs(tr), segs(te)
print({k: round(v.mean(), 3) for k, v in Str.items()}, "share of rows in segment")
mu0, sd0 = O.mean(), O.std()
wbase = LogisticRegression(C=C, max_iter=5000).fit((O - mu0) / sd0, y).coef_[0]
top = [O.columns[i] for i in np.argsort(-np.abs(wbase))[:K]]
def design(Z, S):
    X = Z.copy()
    for s, v in S.items():
        X[f"seg_{s}"] = v
        for c in top: X[f"{c}__x_{s}"] = Z[c].values * v
    return X
fa, fb = [], []
for a, b in folds(y):
    mu, sd = O.iloc[a].mean(), O.iloc[a].std()
    Za, Zb = (O.iloc[a] - mu) / sd, (O.iloc[b] - mu) / sd
    base = LogisticRegression(C=C, max_iter=5000, tol=1e-8).fit(Za, y[a]); fb.append(roc_auc_score(y[b], base.decision_function(Zb)))
    Xa = design(Za, {k: v[a] for k, v in Str.items()}); Xb = design(Zb, {k: v[b] for k, v in Str.items()})
    m = LogisticRegression(C=C, max_iter=5000, tol=1e-8).fit(Xa, y[a]); fa.append(roc_auc_score(y[b], m.decision_function(Xb)))
print(f"base     fold-mean {np.mean(fb):.5f} {np.round(fb,5).tolist()}")
print(f"seg={seg} K={K} fold-mean {np.mean(fa):.5f} {np.round(fa,5).tolist()}  better on {sum(x>y_ for x,y_ in zip(fa,fb))}/5 folds")
Zf, Zt = (O - mu0) / sd0, (T - mu0) / sd0
mf = LogisticRegression(C=C, max_iter=5000, tol=1e-8).fit(design(Zf, Str), y)
pt = mf.predict_proba(design(Zt, Ste))[:, 1]
pd.DataFrame({"id": te["id"], "is_fraud": pt}).to_csv(f"subs/stack_seg_{seg}_K{K}.csv", index=False)
