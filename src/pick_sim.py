"""Second-pick strategy: Kaggle scores the better of two picks on private. With pick 1 = v18a-type mix (proxy for v22a, smoothing adds
about the same shift to every candidate), estimate E[max(AUC1, AUC2)] over 500 random private-size (240k) subsets of the OOF rows."""
import sys, numpy as np, pandas as pd
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score
sys.path.insert(0, "src"); from features import folds
y = pd.read_csv("data/train.csv", usecols=["is_fraud"]).is_fraud.astype(int).values; n = len(y)
lg = lambda r: np.log(r / (1 - r)); L = lambda v: lg((rankdata(np.asarray(v).ravel()) - 0.5) / n)
S0 = L(np.load("oof/stack_wide_plus_v3_mlm_qmap_q17_gp_gp2_qc_yk_nb_g26_C0.03_oof.npy")); sam2 = L(pd.read_csv("ext/sameer2/oof.csv").nested_winner.values)
g12 = L(np.load("ext/gstack/wide_lm_stack_nested.npy")); gcv = L(np.load("oof/gcv_replay_oof.npy")); dk = L(np.load("ext/dk/stack_oof.npy"))
C = {"v18 (pick1)": .125*S0+.125*sam2+.25*g12+.5*gcv, "v17": .25*S0+.25*sam2+.5*g12, "our stack": S0, "sam2": sam2, "g12": g12, "gcv": gcv, "dk": dk,
     "v18 no gcv (S+sam2+g12+dk)": .25*S0+.25*sam2+.25*g12+.25*dk}
rng = np.random.default_rng(0); R = {k: [] for k in C}
for _ in range(500):
    idx = rng.choice(n, 240000, replace=False)
    for k, v in C.items(): R[k].append(roc_auc_score(y[idx], v[idx]))
R = {k: np.array(v) for k, v in R.items()}; p1 = R["v18 (pick1)"]
print(f"pick1 alone: mean {p1.mean():.5f}")
for k, v in R.items():
    if k.startswith("v18 (pick1)"): continue
    print(f"pick2 = {k:28s} mean {v.mean():.5f} | E[max] {np.maximum(p1, v).mean():.5f} (gain {np.maximum(p1, v).mean() - p1.mean():+.6f}) | P(pick2 > pick1) {np.mean(v > p1):.2f}")
