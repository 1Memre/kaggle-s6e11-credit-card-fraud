"""Out-of-box: 'generator hallucination' flags. A GPT-2 generator copies values/combinations it saw in the 20k original rows;
a row whose value or value-PAIR never occurs in the original is a hallucinated row, and its label may be less reliable.
Features (label-free): # columns whose exact value is absent from original; # categorical/int pairs absent from original.
Test as extra inputs to the CLEAN stack (honest 2nd-stage LR)."""
import sys, itertools, numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
sys.path.insert(0, "src"); from features import folds
tr = pd.read_csv("data/train.csv", dtype=str); o = pd.read_csv("data/original.csv", dtype=str); y = tr.is_fraud.astype(float).astype(int).values; n = len(y); F = folds(y)
cols = [c for c in tr.columns if c not in ("id", "is_fraud")]
absent_val = np.zeros(n); per = {}
for c in cols:
    a = ~tr[c].isin(set(o[c])); per[c] = a.values; absent_val += a.values
print("rows with >=1 value absent from original:", round((absent_val > 0).mean(), 4), " fraud rate by count:", pd.Series(y).groupby(np.minimum(absent_val, 4)).agg(["size", "mean"]).round(4).to_dict(), flush=True)
small = [c for c in cols if o[c].nunique() <= 30]
absent_pair = np.zeros(n)
for c1, c2 in itertools.combinations(small, 2):
    k_o = set(o[c1] + "|" + o[c2]); absent_pair += ~(tr[c1] + "|" + tr[c2]).isin(k_o).values
print("absent pairs: mean", absent_pair.mean().round(3), " fraud by bucket:", pd.Series(y).groupby(np.minimum(absent_pair, 5)).agg(["size", "mean"]).round(4).to_dict(), flush=True)
s = np.load("cache/s_clean_oof.npy"); fm = lambda v: np.array([roc_auc_score(y[b], v[b]) for _, b in F])
def st2(extra):
    oo = np.zeros(n)
    for a, b in F:
        Z = np.column_stack([s] + extra); mu, sd = Z[a].mean(0), Z[a].std(0) + 1e-9
        oo[b] = LogisticRegression(C=1.0, max_iter=2000).fit((Z[a] - mu) / sd, y[a]).decision_function((Z[b] - mu) / sd)
    return fm(oo)
r0 = st2([])
for nm, e in [("absent values", [absent_val, absent_val * s]), ("absent pairs", [absent_pair, absent_pair * s]), ("both", [absent_val, absent_pair, absent_val * s, absent_pair * s])]:
    r = st2(e); print(f"{nm:14s} {(r.mean()-r0.mean())*1e5:+.1f}e-5 ({sum(r > r0)}/5)", flush=True)
