"""Five more stacker-level ideas on the CLEAN stack (honest CV; baseline L2 LR C=0.03 = 0.95232):
1) Multi-C average: average decision functions of LRs with C in {0.01, 0.03, 0.1, 0.3} (regularisation-path ensemble).
2) Label-smoothing / self-distillation stacker: targets y' = (1-e)*y + e*p, p = honest OOF stack probability (soft labels via weighted duplicates).
3) PCA-whitened stacker: L2 LR on all principal components of the standardized members (changes what the penalty shrinks).
4) Fold-average stacker: for the scored fold, average 4 LRs each fit on 3 of the 4 training folds vs one LR on all 4 (what a refit does on test).
5) Winsorized inputs: clip each member's logits to its [0.1%, 99.9%] training quantiles before stacking."""
import sys, numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.decomposition import PCA
from sklearn.metrics import roc_auc_score
sys.path.insert(0, "src"); from features import folds
y = pd.read_csv("data/train.csv", usecols=["is_fraud"]).is_fraud.astype(int).values; F = folds(y); n = len(y)
fm = lambda s: np.array([roc_auc_score(y[b], s[b]) for _, b in F])
Od = pd.read_parquet("cache/stack_O.parquet").astype(np.float64); leaky = pd.read_csv("cache/leaky_members.csv").iloc[:, 0].tolist()
O = Od[[c for c in Od.columns if c not in leaky]].values
def fit(Xa, ya, C=0.03, w=None): return LogisticRegression(C=C, max_iter=5000, tol=1e-7).fit(Xa, ya, sample_weight=w)
def std(a, *bs):
    mu, sd = O[a].mean(0), O[a].std(0) + 1e-9; return [(O[i] - mu) / sd for i in (a,) + bs]
base = np.zeros(n)
for a, b in F: Za, Zb = std(a, b); base[b] = fit(Za, y[a]).decision_function(Zb)
B = fm(base); print(f"clean baseline {B.mean():.5f}", flush=True)
def rep(tag, r): print(f"{tag:46s} {(r.mean()-B.mean())*1e5:+6.1f}e-5 ({sum(r > B)}/5)  per-fold {np.round((r-B)*1e5,1).tolist()}", flush=True)
# 1) multi-C
o = np.zeros(n)
for a, b in F:
    Za, Zb = std(a, b); o[b] = np.mean([fit(Za, y[a], C).decision_function(Zb) for C in (0.01, 0.03, 0.1, 0.3)], 0)
rep("1) multi-C average (0.01..0.3)", fm(o))
# 2) label smoothing with honest OOF stack prob (inner OOF within the training folds would be ideal; use base OOF, which is honest w.r.t. each row)
p = 1 / (1 + np.exp(-base))
for e in (0.1, 0.3):
    o = np.zeros(n)
    for a, b in F:
        Za, Zb = std(a, b); t = (1 - e) * y[a] + e * p[a]
        X2 = np.vstack([Za, Za]); y2 = np.r_[np.ones(len(a)), np.zeros(len(a))]; w2 = np.r_[t, 1 - t]
        o[b] = fit(X2, y2, w=w2).decision_function(Zb)
    rep(f"2) label-smoothing stacker e={e}", fm(o))
# 3) PCA-whitened
o = np.zeros(n)
for a, b in F:
    Za, Zb = std(a, b); pc = PCA(whiten=True, random_state=0).fit(Za); o[b] = fit(pc.transform(Za), y[a], 0.03).decision_function(pc.transform(Zb))
rep("3) PCA-whitened stacker", fm(o))
# 4) fold-average vs single fit
o = np.zeros(n); fidx = np.zeros(n, int)
for k, (_, b) in enumerate(F): fidx[b] = k
for k, (a, b) in enumerate(F):
    Za, Zb = std(a, b); parts = [f for f in range(5) if f != k]; preds = []
    for drop in parts:
        keep = fidx[a] != drop; preds.append(fit(Za[keep], y[a][keep]).decision_function(Zb))
    o[b] = np.mean(preds, 0)
rep("4) fold-average of 4 stackers (each 3/4 data)", fm(o))
# 5) winsorized inputs
o = np.zeros(n)
for a, b in F:
    lo, hi = np.quantile(O[a], 0.001, 0), np.quantile(O[a], 0.999, 0); Oa, Ob = np.clip(O[a], lo, hi), np.clip(O[b], lo, hi)
    mu, sd = Oa.mean(0), Oa.std(0) + 1e-9; o[b] = fit((Oa - mu) / sd, y[a]).decision_function((Ob - mu) / sd)
rep("5) winsorized member logits [0.1%,99.9%]", fm(o))
