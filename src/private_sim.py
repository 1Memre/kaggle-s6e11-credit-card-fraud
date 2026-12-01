"""Simulate the private board on OOF rows: many random 240k-row 'private' subsets (the private board is ~80% of 300k test rows).
Compares candidate final picks by mean AUC, spread, and how often each one beats the others."""
import numpy as np, pandas as pd
from scipy.stats import rankdata
y = pd.read_csv("data/train.csv", usecols=["is_fraud"]).is_fraud.astype(int).values
lg = lambda r: np.log(r / (1 - r)); rk = lambda v: lg((rankdata(v) - 0.5) / len(v))
v6 = np.load("oof/stack_wide_plus_v3_mlm_qmap_C0.01_oof.npy"); g12 = np.load("ext/gstack/wide_lm_stack_nested.npy").astype(float)
sam = pd.read_csv("ext/sameer/oof.csv").nested_winner.values
C = {"v6": rk(v6), "v7": .5 * rk(v6) + .5 * rk(g12), "v8": .25 * rk(v6) + .25 * rk(sam) + .5 * rk(g12), "goodpjw": rk(g12), "sameer": rk(sam)}
def auc(yy, s):
    r = rankdata(s); n1 = yy.sum(); return (r[yy == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * (len(yy) - n1))
rs = np.random.RandomState(0); R = {k: [] for k in C}
for _ in range(300):
    idx = rs.choice(len(y), 240000, replace=False)
    for k, s in C.items(): R[k].append(auc(y[idx], s[idx]))
R = pd.DataFrame(R)
print("private-like subsets (240k rows, 300 draws):")
print(pd.DataFrame({"mean": R.mean(), "sd": R.std()}).round(5).to_string())
for a, b in [("v8", "v7"), ("v8", "v6"), ("v7", "v6"), ("v8", "goodpjw")]:
    g = R[a] - R[b]; print(f"{a} beats {b} in {np.mean(g > 0):.0%} of draws (mean gap {g.mean():+.5f})")
