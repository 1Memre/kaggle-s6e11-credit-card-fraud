"""v84a = v76a recipe with (1) two-stage 'all' stack: stage-2 LR (301 members) fit on top 30% of stage-1, re-scores that region (gamma 1, scale-aligned),
(2) extra smoothing key card_age|channel lambda 0.1 after rec. CV (src/combo_small30.py): q0.7 l0.1 +2.37 (5/5); grid nested +2.19 (4/5)."""
import numpy as np, pandas as pd
from scipy.stats import rankdata, spearmanr
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
Q, LAM = .7, .1
# ---------- test side
exec(open("src/make_final_cands.py").read().split("CANDT =")[0])
X = np.load("cache/O_all.npy").astype(np.float64); XT = np.load("cache/T_all.npy").astype(np.float64)
ytr = pd.read_csv("data/train.csv", usecols=["is_fraud"]).is_fraud.astype(int).values
S1o = np.load("oof/stack_combo_all_oof.npy"); S1o = np.log(S1o / (1 - S1o)) if S1o.max() <= 1 else S1o
S1t = np.load("oof/stack_combo_all_test.npy"); S1t = np.log(S1t / (1 - S1t))
ta = np.where(S1o >= np.quantile(S1o, Q))[0]; tt = np.where(S1t >= np.quantile(S1t, Q))[0]
mu, sd = X[ta].mean(0), X[ta].std(0) + 1e-9
m = LogisticRegression(C=0.03, max_iter=3000, tol=1e-6).fit((X[ta] - mu) / sd, ytr[ta])
# scale alignment: map stage-2 to stage-1 test scale (fit on test top rows: S1t ~ L2t)
l2t = m.decision_function((XT[tt] - mu) / sd); A_ = np.polyfit(l2t, S1t[tt], 1)
S2t = S1t.copy(); S2t[tt] = np.polyval(A_, l2t)
print("test top rows", len(tt), "spearman stage1 vs stage2 in top", round(spearmanr(S1t[tt], l2t).correlation, 5), flush=True)
kvt = (tes.card_age_months.astype(str) + "|" + tes.channel.astype(str)).values
def buildt(stk, lam):
    s = rec(.85 * lgr(.4 * lgr(stk) + .1 * sam2t + .5 * gcvt) + .15 * Wt)
    if lam: s = sm(s, kvt, lam)
    s2 = s.copy(); s2[zall] = s[~zall].min() - 10 + rankdata(s[zall]) / zall.sum(); return s2
t76 = buildt(S1t, 0); t84 = buildt(S2t, LAM)
v76f = pd.read_csv("subs/v76a.csv").set_index("id").loc[ids].is_fraud.values
print("rebuilt v76a vs file 1-rho", 1 - spearmanr(t76, v76f).correlation)
pd.DataFrame({"id": ids, "is_fraud": 1 / (1 + np.exp(-t84))}).to_csv("subs/v84a.csv", index=False)
mt = 1 - spearmanr(t84, t76).correlation; print("TEST v84a vs v76a 1-rho", mt, flush=True)
# ---------- OOF side (same as combo_small30, q0.7 l0.1)
exec(open("src/cmp_73_74.py").read().split("S = lgr(")[0])
S1 = lgr(np.load("oof/stack_combo_all_oof.npy")); kv = (raw.card_age_months.astype(str) + "|" + raw.channel.astype(str)).values
s = S1.copy()
for a, b in F:
    t = np.quantile(S1[a], Q); a2 = a[S1[a] >= t]; b2 = b[S1[b] >= t]
    mu, sd = X[a2].mean(0), X[a2].std(0) + 1e-9; mm = LogisticRegression(C=0.03, max_iter=3000, tol=1e-6).fit((X[a2] - mu) / sd, y[a2])
    A_ = np.polyfit(mm.decision_function((X[a2] - mu) / sd), S1[a2], 1); s[b2] = np.polyval(A_, mm.decision_function((X[b2] - mu) / sd))
def mixo(stk, lam):
    p = rec(.85 * lgr(.4 * lgr(stk) + .1 * C["sam2"] + .5 * C["gcv"]) + .15 * C["wall"])
    if lam: p = smooth(p, kv, lam)
    return zf(p)
o76 = mixo(S1, 0); o84 = mixo(s, LAM); f76, f84 = fm(o76), fm(o84)
print(f"OOF v84a {f84.mean():.6f} vs v76a {(f84.mean()-f76.mean())*1e5:+.2f} ({(f84>f76).sum()}/5) {np.round((f84-f76)*1e5,1)}")
mo = 1 - spearmanr(o84, o76).correlation; print("OOF 1-rho", mo, " drift ratio test/oof", round(mt / mo, 2))
rng = np.random.RandomState(3); D = []
for _ in range(200):
    idx = np.concatenate([rng.choice(b, len(b), replace=True) for _, b in F]); D.append(roc_auc_score(y[idx], o84[idx]) - roc_auc_score(y[idx], o76[idx]))
D = np.array(D) * 1e5; print(f"bootstrap {D.mean():+.2f} [5%..95% {np.percentile(D,5):+.2f}..{np.percentile(D,95):+.2f}] P(>v76a)={np.mean(D>0):.2f}")
