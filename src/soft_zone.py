"""29 Nov: SOFT demotion (not hard bottom) of low-fraud boxes just outside the expanded zones, fully nested:
per held-out fold, search boxes (base all/clean x velocity<=a x risk<=b) + shift delta on the 4 other folds, apply best to held-out."""
import numpy as np, pandas as pd, itertools
exec(open("src/cv_ideas29.py").read().split("K = list(C)")[0])
from sklearn.metrics import roc_auc_score
mixf = .125 * C["st"] + .125 * C["sam2"] + .25 * C["g12"] + .5 * C["gcv"]; S = lgr(.7 * lgr(mixf) + .3 * C["wall"])
S0 = S.copy(); S0[ze] = S.min() - 10
ref = fm(S0)
VA = [4.1, 6, 8, 10, 12, 15, 18, 22]; RB = [15, 20, 25, 30, 35, 40, 45]; D = [0.1, 0.2, 0.4, 0.7, 1.0]
boxes = []
for base_nm, base in [("all", np.ones(n, bool)), ("clean", cl)]:
    for a_, b_ in itertools.product(VA, RB):
        m = base & (v <= a_) & (r <= b_) & ~ze
        if m.sum() >= 2000: boxes.append((base_nm, a_, b_, m))
print("boxes", len(boxes), flush=True)
out = []
for f, (a, b) in enumerate(F):
    ta = np.zeros(n, bool); ta[a] = True
    def auc_folds(x): return np.mean([roc_auc_score(y[bb], x[bb]) for k, (aa, bb) in enumerate(F) if k != f])
    base_s = auc_folds(S0); best = (0, None, 0)
    for bx in boxes:
        m = bx[3]
        for d in D:
            x = S0.copy(); x[m] -= d; g_ = auc_folds(x) - base_s
            if g_ > best[0]: best = (g_, bx[:3], d)
    if best[1] is None: out.append(0.0); print(f"fold {f}: no box", flush=True); continue
    m = [bx for bx in boxes if bx[:3] == best[1]][0][3]; x = S0.copy(); x[m] -= best[2]
    gain = roc_auc_score(y[b], x[b]) - roc_auc_score(y[b], S0[b]); out.append(gain)
    print(f"fold {f}: pick {best[1]} delta {best[2]} (in-4-fold +{best[0]*1e5:.2f}e-5, rows {m.sum()}, train frauds {int(y[m].sum())}) -> held-out {gain*1e5:+.2f}e-5", flush=True)
print("NESTED soft-zone gain", np.round(np.mean(out) * 1e5, 2), "e-5", f"({sum(g > 0 for g in out)}/5)")
