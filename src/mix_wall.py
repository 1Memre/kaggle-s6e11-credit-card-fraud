"""29 Nov: DavutKursun 'The 0.9526 Wall' nested stack (stack_all / stack_short) as a MIX component on top of our mix (+ expanded zones).
Fold check, OOF AUC, weight grid with nested selection."""
import numpy as np, pandas as pd
src = open("src/nbr_smooth.py").read().split("S0 = St(")[0]; exec(src)
from sklearn.metrics import roc_auc_score
from scipy.stats import rankdata
exec(open("src/zone_areeb.py").read().split("so = np.load")[0].split("from sklearn.metrics import roc_auc_score")[1])
lgr = lambda v: (lambda r: np.log(r / (1 - r)))((rankdata(v) - 0.5) / len(v))
so = np.load("oof/stack_v32_oof.npy")
comps = [L(so), L(pd.read_csv("ext/sameer2/oof.csv").nested_winner.values), L(np.load("ext/gstack/wide_lm_stack_nested.npy")), L(np.load("oof/gcv_replay_oof.npy"))]
S = lgr(sum(w * c for w, c in zip((.125, .125, .25, .5), comps)))
W_ = pd.read_csv("ext/wall/oof_wall_stack.csv").sort_values("id")
f = np.zeros(n, int)
for k, (a, b) in enumerate(F): f[b] = k
print("fold match", (W_.fold.values == f).mean())
def fz(x): x = x.copy(); x[ze] = x.min() - 10; return np.array([roc_auc_score(y[b], x[b]) for a, b in F])
print("our mix+zones", fz(S).mean().round(6), "| own stack v32", fz(lgr(so)).mean().round(6))
for col in ["stack_all", "stack_short"]:
    M = lgr(W_[col].values); print(f"\n{col}: OOF {roc_auc_score(y, M):.6f} +zones {fz(M).mean():.6f} spearman w/ mix {np.corrcoef(M, S)[0,1]:.4f}")
    Wg = [0, .1, .2, .25, .3, .35, .4, .5, .6]
    A = np.array([fz((1 - w) * S + w * M) for w in Wg]); base = A[0]
    for w, r in zip(Wg, A): print(f"  w={w:.2f} CV {r.mean():.6f} delta {(r.mean()-base.mean())*1e5:+.2f}e-5 ({(r > base).sum()}/5) {np.round((r-base)*1e5,1)}")
    nest = [A[np.argmax(np.delete(A, k, 1).mean(1)), k] - base[k] for k in range(5)]
    print("  nested-selected gain", np.round(np.mean(nest) * 1e5, 2), "e-5 per fold", np.round(np.array(nest) * 1e5, 1))
