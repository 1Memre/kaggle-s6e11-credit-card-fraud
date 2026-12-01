"""29 Nov: v72a = v68a recipe with FIXED weights (stack 0.125, Wall 0.3); stack = v32 members + 21 clean new members (kiza123123 exp05/06b/09/10/11,
goutamsharma12 digit-transformer/TabM/res-GBDT/GAM/LM, kanuriviveknag JAX). Stack +8.8e-5 (4/5); mix at fixed weights +1.34e-5 (5/5)."""
import numpy as np, pandas as pd
from scipy.stats import rankdata, spearmanr
exec(open("src/make_v68.py").read().split("Wt = lgr(")[0])
Wt = lgr(pd.read_csv("ext/wall/test_wall_stack.csv").set_index("id").loc[ids].stack_all.values)
st = lgr(np.load("oof/stack_v72_test.npy"))
sam2 = lgr(pd.read_csv("ext/sameer2/submission.csv").set_index("id").loc[ids].is_fraud.values)
g12 = lgr(np.load("ext/gstack/wide_lm_stack_test.npy"))
gcv = lgr(pd.read_csv("ext/gcv/submission_cv.csv").set_index("id").loc[ids].is_fraud.values)
assert (pd.read_csv("subs/v32n.csv").id.values == ids).all()
ws, ww = 0.125, 0.3
mixv = ws * st + (1 - ws) * (.125 / .875 * sam2 + .25 / .875 * g12 + .5 / .875 * gcv)
s = rec((1 - ww) * lgr(mixv) + ww * Wt); s2 = s.copy(); s2[zall] = s[~zall].min() - 10 + rankdata(s[zall]) / zall.sum()
pd.DataFrame({"id": ids, "is_fraud": 1 / (1 + np.exp(-s2))}).to_csv("subs/v72a.csv", index=False)
v68 = pd.read_csv("subs/v68a.csv").set_index("id").loc[ids].is_fraud.values
print("v72a 1-spearman vs v68a", 1 - spearmanr(s2, v68).correlation)
# sanity: rebuild v68-equivalent from pieces (stack v32 test at 0.125) and compare to v68a
st0 = lgr(np.load("oof/stack_v32_test.npy")); m0 = .125 * st0 + .875 * (.125 / .875 * sam2 + .25 / .875 * g12 + .5 / .875 * gcv)
s0 = rec(.7 * lgr(m0) + .3 * Wt); print("rebuilt-v68 vs v68a spearman", spearmanr(s0[~zall], np.log(v68 / (1 - v68))[~zall]).correlation)
