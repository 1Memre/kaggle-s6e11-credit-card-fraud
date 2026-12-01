import numpy as np, pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score
exec(open("src/cmp_73_74.py").read().split("S = lgr(")[0])
SA = lgr(np.load("oof/stack_combo_all_oof.npy"))
pre = lambda dk, a, b, d, ww: (1 - ww) * lgr(a * SA + b * C["sam2"] + d * dk + .5 * C["gcv"]) + ww * C["wall"]
ref = fm(zf(rec(pre(0, .4, .1, 0, .15)))); print("v76a", ref.mean().round(6))
for nm in ["18_wide_stack", "18_wide_mix"]:
    dk = lgr(np.load(f"ext/dk29/{nm}_oof.npy").astype(float)); print(nm, "OOF", round(roc_auc_score(y, dk), 6), "corr SA", round(np.corrcoef(dk, SA)[0, 1], 4), "g12", round(np.corrcoef(dk, C["g12"])[0, 1], 4))
    for a, b, d in [(.4, 0, .1), (.35, .05, .1), (.3, .1, .1), (.4, .05, .05)]:
        r_ = fm(zf(rec(pre(dk, a, b, d, .15)))); print(f"   stack {a} sam2 {b} dk {d}: {(r_.mean()-ref.mean())*1e5:+.2f} ({(r_>ref).sum()}/5)")
