"""ALTUNOK S6E9 idea #4: deterministic rules. Find large pure regions (fraud rate 0 or very high) with a fold-honest decision tree,
and check if forcing the clean stack's score there (to min / max) improves AUC."""
import sys, numpy as np, pandas as pd
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import roc_auc_score
sys.path.insert(0, "src"); from features import *
tr, te, y, _ = load(); n = len(tr); F = folds(y)
X = tr[NUMS + BOOLS].astype(float).copy()
for c in CAT_STR: X[c] = pd.Categorical(tr[c]).codes
s = np.load("cache/s_clean_oof.npy"); fm = lambda v: np.array([roc_auc_score(y[b], v[b]) for _, b in F]); base = fm(s)
for depth, minleaf in [(6, 500), (8, 300), (10, 200)]:
    out0 = np.zeros(n, bool); out1 = np.zeros(n, bool)
    for a, b in F:
        t = DecisionTreeClassifier(max_depth=depth, min_samples_leaf=minleaf, random_state=0).fit(X.values[a], y[a])
        la, lb = t.apply(X.values[a]), t.apply(X.values[b]); r = pd.Series(y[a]).groupby(la).agg(["mean", "size"])
        z = r.index[(r["mean"] == 0)]; o = r.index[r["mean"] >= 0.9]
        out0[b] = np.isin(lb, z); out1[b] = np.isin(lb, o)
    s2 = s.copy(); s2[out0] = s.min() - 1; s3 = s2.copy(); s3[out1] = s.max() + 1
    print(f"depth {depth} leaf {minleaf}: zero-fraud region {out0.mean():.3f} of rows (true fraud there {y[out0].sum()}), high region {out1.mean():.4f};"
          f" force-0 {(fm(s2).mean()-base.mean())*1e5:+.1f}e-5, +force-1 {(fm(s3).mean()-base.mean())*1e5:+.1f}e-5")
