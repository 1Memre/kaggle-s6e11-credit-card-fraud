"""v85a = v76a recipe with the 'all' combo stack (301 members) at C=1 (instead of 0.03) + extra smoothing key card_age|channel lambda 0.1.
CV (src/ts_eval30.py, evalq0): vs v76a +8.28 (5/5), vs v84a +5.93 (5/5); nested over 30 configs picks C1 every fold (+6.27 vs v84a).
Stack-alone AUC is slightly LOWER at C1 (0.952671 vs 0.952785) -> gain is complementarity inside the mix: check test drift."""
import numpy as np, pandas as pd
from scipy.stats import rankdata, spearmanr
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
CC, LAM = 1.0, .1
exec(open("src/make_final_cands.py").read().split("CANDT =")[0])
X = np.load("cache/O_all.npy").astype(np.float64); XT = np.load("cache/T_all.npy").astype(np.float64)
ytr = pd.read_csv("data/train.csv", usecols=["is_fraud"]).is_fraud.astype(int).values
mu, sd = X.mean(0), X.std(0) + 1e-9
St = LogisticRegression(C=CC, max_iter=5000, tol=1e-8).fit((X - mu) / sd, ytr).decision_function((XT - mu) / sd)
S03 = np.load("oof/stack_combo_all_test.npy")
print("test stack C1 vs C0.03 spearman", round(spearmanr(St, S03).correlation, 6), flush=True)
kvt = (tes.card_age_months.astype(str) + "|" + tes.channel.astype(str)).values
def buildt(stk, lam):
    s = rec(.85 * lgr(.4 * lgr(stk) + .1 * sam2t + .5 * gcvt) + .15 * Wt)
    if lam: s = sm(s, kvt, lam)
    s2 = s.copy(); s2[zall] = s[~zall].min() - 10 + rankdata(s[zall]) / zall.sum(); return s2
t76 = buildt(S03, 0); t85 = buildt(St, LAM)
pd.DataFrame({"id": ids, "is_fraud": 1 / (1 + np.exp(-t85))}).to_csv("subs/v85a.csv", index=False)
t84 = pd.read_csv("subs/v84a.csv").set_index("id").loc[ids].is_fraud.values
mt = 1 - spearmanr(t85, t76).correlation; print("TEST v85a vs v76a 1-rho", mt, " vs v84a", 1 - spearmanr(t85, t84).correlation, flush=True)
# stack-level drift: test stack move vs OOF stack move
exec(open("src/cmp_73_74.py").read().split("S = lgr(")[0])
S1 = lgr(np.load("oof/stack_combo_all_oof.npy")); s1c = np.load("cache/ts/q0.0_C1.0.npy")
ms_o = 1 - spearmanr(s1c, S1).correlation; ms_t = 1 - spearmanr(St, S03).correlation
print("STACK move OOF", ms_o, "TEST", ms_t, "ratio", round(ms_t / ms_o, 2))
kv = (raw.card_age_months.astype(str) + "|" + raw.channel.astype(str)).values
def mixo(stk, lam):
    p = rec(.85 * lgr(.4 * lgr(stk) + .1 * C["sam2"] + .5 * C["gcv"]) + .15 * C["wall"])
    if lam: p = smooth(p, kv, lam)
    return zf(p)
o76 = mixo(S1, 0); o85 = mixo(s1c, LAM); f76, f85 = fm(o76), fm(o85)
mo = 1 - spearmanr(o85, o76).correlation
print(f"OOF v85a {f85.mean():.6f} vs v76a {(f85.mean()-f76.mean())*1e5:+.2f} ({(f85>f76).sum()}/5); MIX move OOF {mo:.2e} TEST {mt:.2e} ratio {mt/mo:.2f}")
rng = np.random.RandomState(5); D = []
for _ in range(200):
    idx = np.concatenate([rng.choice(b, len(b), replace=True) for _, b in F]); D.append(roc_auc_score(y[idx], o85[idx]) - roc_auc_score(y[idx], o76[idx]))
D = np.array(D) * 1e5; print(f"bootstrap {D.mean():+.2f} [5%..95% {np.percentile(D,5):+.2f}..{np.percentile(D,95):+.2f}] P(>v76a)={np.mean(D>0):.2f}")
# public/private split sim
pubD = []
for _ in range(200):
    pub = rng.rand(n) < .2; pi = np.where(pub)[0]; pubD.append(roc_auc_score(y[pi], o85[pi]) - roc_auc_score(y[pi], o76[pi]))
pubD = np.array(pubD) * 1e5; print(f"20% public sim: mean {pubD.mean():+.2f} sd {pubD.std():.2f} P(public down)={np.mean(pubD<0):.2f}")
