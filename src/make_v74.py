"""29 Nov: v74a = mix 0.375 combo-stack + 0.125 sameer2 + 0.5 gcv (gcv share UNCHANGED vs v68a, goodpjw g12 dropped), Wall 0.2. CV +8.59e-5 (5/5); nested +10.7 at stack 0.5. Was: v73a = stack (v32 + 21 nn29 + Davut lm/mlp; 256 cols, no Samet) at 0.375 of the mix, Wall 0.2; smoothing; expanded zones.
CV nested +7.46e-5 (5/5, every fold picked 0.375/0.2). Same TYPE of move as v70a (public -3) -> public test decides."""
import numpy as np, pandas as pd
from scipy.stats import rankdata, spearmanr
exec(open("src/make_v68.py").read().split("Wt = lgr(")[0])
Wt = lgr(pd.read_csv("ext/wall/test_wall_stack.csv").set_index("id").loc[ids].stack_all.values)
st = lgr(np.load("oof/stack_combo_nndv_test.npy"))
sam2 = lgr(pd.read_csv("ext/sameer2/submission.csv").set_index("id").loc[ids].is_fraud.values)
g12 = lgr(np.load("ext/gstack/wide_lm_stack_test.npy"))
gcv = lgr(pd.read_csv("ext/gcv/submission_cv.csv").set_index("id").loc[ids].is_fraud.values)
assert (pd.read_csv("subs/v32n.csv").id.values == ids).all()
ws, ww = 0.375, 0.2  # unused below
mixv = 0.375 * st + 0.125 * sam2 + 0.0 * g12 + 0.5 * gcv   # gcv share FIXED at 0.5 (as v68a); g12 replaced by our stack
s = rec((1 - ww) * lgr(mixv) + ww * Wt); s2 = s.copy(); s2[zall] = s[~zall].min() - 10 + rankdata(s[zall]) / zall.sum()
pd.DataFrame({"id": ids, "is_fraud": 1 / (1 + np.exp(-s2))}).to_csv("subs/v74a.csv", index=False)
v68 = pd.read_csv("subs/v68a.csv").set_index("id").loc[ids].is_fraud.values
print("v74a 1-spearman vs v68a", 1 - spearmanr(s2, v68).correlation)
# sanity: rebuild v68-equivalent from pieces (stack v32 test at 0.125) and compare to v68a
st0 = lgr(np.load("oof/stack_v32_test.npy")); m0 = .125 * st0 + .875 * (.125 / .875 * sam2 + .25 / .875 * g12 + .5 / .875 * gcv)
s0 = rec(.7 * lgr(m0) + .3 * Wt); print("rebuilt-v68 vs v68a spearman", spearmanr(s0[~zall], np.log(v68 / (1 - v68))[~zall]).correlation)
