"""29 Nov: v70a = CV-track: stack (v32 members + Davut own lm_gpt2_seed2027 + realmlp; leak-clean, test drift ratio 0.78-0.87 like other members)
at 0.375 of the mix, sameer2/gstack/gcv rest (v18 proportions), Wall 0.3; v32c smoothing; expanded zones. CV vs v68a +3.10e-5 (5/5); nested grid +3.6 (4/5)."""
import numpy as np, pandas as pd
from scipy.stats import rankdata, spearmanr
exec(open("src/make_v68.py").read().split("Wt = lgr(")[0])
Wt = lgr(pd.read_csv("ext/wall/test_wall_stack.csv").set_index("id").loc[ids].stack_all.values)
st = lgr(np.load("oof/stack_v70lmmlp_test.npy"))
sam2 = lgr(pd.read_csv("ext/sameer2/submission.csv").set_index("id").loc[ids].is_fraud.values)
g12 = lgr(np.load("ext/gstack/wide_lm_stack_test.npy"))
gcv = lgr(pd.read_csv("ext/gcv/submission_cv.csv").set_index("id").loc[ids].is_fraud.values)
assert (pd.read_csv("subs/v32n.csv").id.values == ids).all()
ws, ww = 0.375, 0.3
mixv = ws * st + (1 - ws) * (.125 / .875 * sam2 + .25 / .875 * g12 + .5 / .875 * gcv)
s = rec((1 - ww) * lgr(mixv) + ww * Wt); s2 = s.copy(); s2[zall] = s[~zall].min() - 10 + rankdata(s[zall]) / zall.sum()
pd.DataFrame({"id": ids, "is_fraud": 1 / (1 + np.exp(-s2))}).to_csv("subs/v70a.csv", index=False)
v68 = pd.read_csv("subs/v68a.csv").set_index("id").loc[ids].is_fraud.values
print("v70a 1-spearman vs v68a", 1 - spearmanr(s2, v68).correlation)
# sanity: rebuild v68-equivalent from pieces (stack v32 test at 0.125) and compare to v68a
st0 = lgr(np.load("oof/stack_v32_test.npy")); m0 = .125 * st0 + .875 * (.125 / .875 * sam2 + .25 / .875 * g12 + .5 / .875 * gcv)
s0 = rec(.7 * lgr(m0) + .3 * Wt); print("rebuilt-v68 vs v68a spearman", spearmanr(s0[~zall], np.log(v68 / (1 - v68))[~zall]).correlation)
