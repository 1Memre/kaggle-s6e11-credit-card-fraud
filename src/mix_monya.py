"""29 Nov: monya1 34-model LM stack OOF (0.95180) as an extra MIX component on top of the v36/v66 mix (+ expanded zones).
Weight grid with nested (leave-one-fold) selection, per-fold deltas."""
import numpy as np, pandas as pd
src = open("src/nbr_smooth.py").read().split("S0 = St(")[0]; exec(src)
from sklearn.metrics import roc_auc_score
exec(open("src/zone_areeb.py").read().split("so = np.load")[0].split("from sklearn.metrics import roc_auc_score")[1])
so = np.load("oof/stack_v32_oof.npy")
comps = [L(so), L(pd.read_csv("ext/sameer2/oof.csv").nested_winner.values), L(np.load("ext/gstack/wide_lm_stack_nested.npy")), L(np.load("oof/gcv_replay_oof.npy"))]
s = sum(w * c for w, c in zip((.125, .125, .25, .5), comps))
m = np.load("ext/monyapack/monya1_34m_lm_stack.npz")["oof_logit"].astype(float); mr = L((pd.Series(m).rank().values - .5) / n) if False else None
from scipy.stats import rankdata
lgr = lambda v: (lambda r: np.log(r / (1 - r)))((rankdata(v) - 0.5) / len(v))
M = lgr(m); S = lgr(s)
def fz(x): x = x.copy(); x[ze] = x.min() - 10; return np.array([roc_auc_score(y[b], x[b]) for a, b in F])
W = [0, .05, .1, .15, .2, .25, .3, .4]
A = np.array([fz((1 - w) * S + w * M) for w in W]); base = A[0]
for w, r in zip(W, A): print(f"w={w:.2f} CV {r.mean():.6f} delta {(r.mean()-base.mean())*1e5:+.2f}e-5 ({(r > base).sum()}/5) {np.round((r-base)*1e5,1)}")
nest = [A[np.argmax(np.delete(A, f, 1).mean(1)), f] - base[f] for f in range(5)]
print("nested-selected gain", np.round(np.mean(nest) * 1e5, 2), "e-5 per fold", np.round(np.array(nest) * 1e5, 1))
