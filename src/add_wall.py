"""29 Nov: leak test of DavutKursun Wall stack_all / stack_short (same-fold group-mean jump) + as member of our stacks."""
import numpy as np, pandas as pd
src = open("src/add_next2060.py").read(); pre = src.split("new = {}")[0]; exec(pre)
from scipy.stats import rankdata
lgr = lambda v: (lambda r: np.log(r / (1 - r)))((rankdata(v) - 0.5) / len(v))
W_ = pd.read_csv("ext/wall/oof_wall_stack.csv").sort_values("id")
for nm in []:
    w = lgr(W_[nm].values)
    sm = np.bincount(g, weights=w); gm = np.where(c[g] > 1, (sm[g] - w) / np.maximum(c[g] - 1, 1), w)
    l0 = cv(np.column_stack([O["gpt2"].values, w])).mean(); l1 = cv(np.column_stack([O["gpt2"].values, w, gm])).mean()
    print(f"{nm}: OOF {roc_auc_score(y, w):.5f} leak jump {(l1 - l0) * 1e5:+.1f}e-5", flush=True)
# baselines: our own trusted stack / mix components
for nm, v in [("own stack v32", np.load("oof/stack_v32_oof.npy")), ("gstack nested", np.load("ext/gstack/wide_lm_stack_nested.npy")),
              ("sameer2 nested", pd.read_csv("ext/sameer2/oof.csv").nested_winner.values), ("gcv replay", np.load("oof/gcv_replay_oof.npy"))]:
    w = lgr(v); sm = np.bincount(g, weights=w); gm = np.where(c[g] > 1, (sm[g] - w) / np.maximum(c[g] - 1, 1), w)
    l0 = cv(np.column_stack([O["gpt2"].values, w])).mean(); l1 = cv(np.column_stack([O["gpt2"].values, w, gm])).mean()
    print(f"{nm}: OOF {roc_auc_score(y, w):.5f} leak jump {(l1 - l0) * 1e5:+.1f}e-5", flush=True)
