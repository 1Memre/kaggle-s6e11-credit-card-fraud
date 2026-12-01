"""Four new out-of-box ideas, all scored on the CLEAN stack (honest CV, leaky members dropped; baseline L2 LR C=0.03 = 0.95232):
A) Original-data kNN: fraud rate of the k nearest ORIGINAL (20k) rows in standardized feature space (label-free w.r.t. train) -> 2nd stage.
B) Bilateral smoothing: same-fold group mean (hours exact / balance int) weighted by how close the neighbours' scores are (robust filter).
C) Group-specific penalty: give LM members (gpt2/mlm/g26/masaya/lm7/megayak/g2026) a weaker L2 penalty by up-scaling their columns.
D) Random-subspace stacker: average of 20 L2 LRs each on a random 50% of members (decorrelates the members' weights)."""
import sys, numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import NearestNeighbors
from sklearn.metrics import roc_auc_score
sys.path.insert(0, "src"); from features import folds, NUMS, BOOLS, CAT_STR
y = pd.read_csv("data/train.csv", usecols=["is_fraud"]).is_fraud.astype(int).values; F = folds(y); n = len(y)
fold = np.zeros(n, int)
for k, (_, b) in enumerate(F): fold[b] = k
fm = lambda s: np.array([roc_auc_score(y[b], s[b]) for _, b in F])
Od = pd.read_parquet("cache/stack_O.parquet").astype(np.float64); leaky = pd.read_csv("cache/leaky_members.csv").iloc[:, 0].tolist()
cols = [c for c in Od.columns if c not in leaky]; O = Od[cols].values
s = np.load("cache/s_clean_oof.npy"); B = fm(s); print(f"clean baseline {B.mean():.5f}", flush=True)
def rep(tag, r): print(f"{tag:42s} {(r.mean()-B.mean())*1e5:+6.1f}e-5 ({sum(r > B)}/5)  per-fold {np.round((r-B)*1e5,1).tolist()}", flush=True)
def st2(extra, C=1.0):
    o = np.zeros(n)
    for a, b in F:
        Z = np.column_stack([s] + extra); mu, sd = Z[a].mean(0), Z[a].std(0) + 1e-9
        o[b] = LogisticRegression(C=C, max_iter=2000).fit((Z[a] - mu) / sd, y[a]).decision_function((Z[b] - mu) / sd)
    return fm(o)
# A) original-data kNN
tr = pd.read_csv("data/train.csv"); org = pd.read_csv("data/original.csv")
def feat(d):
    X = d[NUMS].astype(float).copy()
    for c in BOOLS: X[c] = d[c].astype(str).isin(["True", "1", "1.0"]).astype(float)
    for c in CAT_STR:
        for v in sorted(org[c].unique()): X[f"{c}={v}"] = (d[c] == v).astype(float)
    return X.values
Xo, Xt = feat(org), feat(tr); mu, sd = Xo.mean(0), Xo.std(0) + 1e-9; Xo, Xt = (Xo - mu) / sd, (Xt - mu) / sd
nn = NearestNeighbors(n_neighbors=100).fit(Xo); idx = nn.kneighbors(Xt, return_distance=False); yo = org.is_fraud.values
for k in (10, 100):
    ko = yo[idx[:, :k]].mean(1); print(f"   orig-kNN k={k} alone AUC {roc_auc_score(y, ko):.4f}", flush=True); rep(f"A) original-data kNN k={k}", st2([ko, ko * s]))
# B) bilateral smoothing (same-fold groups, honest)
raw = pd.read_csv("data/train.csv", dtype=str, usecols=["hours_since_last_txn", "account_balance_usd"])
def bil(st, kv, lam, tau):
    g = pd.factorize(pd.Series(kv).astype(str) + "#" + pd.Series(fold).astype(str))[0]; order = np.argsort(g, kind="stable"); gs = g[order]; vs = st[order]
    out = st.copy(); starts = np.flatnonzero(np.r_[True, gs[1:] != gs[:-1]]); ends = np.r_[starts[1:], len(gs)]
    res = np.empty(len(gs))
    for i0, i1 in zip(starts, ends):
        v = vs[i0:i1]
        if len(v) == 1: res[i0:i1] = v; continue
        if len(v) > 400: v_ = v; W = None
        d = v[:, None] - v[None, :] if len(v) <= 400 else None
        if d is None: res[i0:i1] = v; continue
        W = np.exp(-(d / tau) ** 2); np.fill_diagonal(W, 0); ws = W.sum(1)
        me = np.where(ws > 1e-9, (W @ v) / np.maximum(ws, 1e-9), v); res[i0:i1] = v + lam * ws / (ws + 1) * (me - v)
    out[order] = res; return out
for tau in (0.5, 1.5):
    for lam in (0.1, 0.2):
        r = fm(bil(bil(s, raw.hours_since_last_txn.values, lam, tau), raw.account_balance_usd.str.split(".").str[0].values, lam, tau)); rep(f"B) bilateral smoothing tau={tau} lam={lam}", r)
# C) group-specific penalty
lm = [i for i, c in enumerate(cols) if c in ("gpt2", "mlm", "g26", "q_masaya_gpt2", "q_lm7_5fold", "q_megayak_5f_lm", "q_gpt2_seed2026")]
print("   LM members:", [cols[i] for i in lm], flush=True)
for scale in (2.0, 4.0):
    o = np.zeros(n)
    for a, b in F:
        mu, sd = O[a].mean(0), O[a].std(0) + 1e-9; sc = np.ones(O.shape[1]); sc[lm] = scale
        o[b] = LogisticRegression(C=0.03, max_iter=5000, tol=1e-7).fit((O[a] - mu) / sd * sc, y[a]).decision_function((O[b] - mu) / sd * sc)
    rep(f"C) LM penalty weaker (scale {scale})", fm(o))
# D) random-subspace stacker
rng = np.random.default_rng(0); masks = [rng.random(O.shape[1]) < 0.5 for _ in range(20)]; o = np.zeros(n)
for a, b in F:
    mu, sd = O[a].mean(0), O[a].std(0) + 1e-9; Za, Zb = (O[a] - mu) / sd, (O[b] - mu) / sd
    o[b] = np.mean([LogisticRegression(C=0.03, max_iter=3000, tol=1e-6).fit(Za[:, m], y[a]).decision_function(Zb[:, m]) for m in masks], 0)
rep("D) random-subspace stacker (20 x 50%)", fm(o))
