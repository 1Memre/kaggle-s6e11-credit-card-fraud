"""Honest OOF replay of goodpjw2008's CV-led file (ext/gcv/submission_cv.csv, public 0.95387): regress its test logit-ranks on the
test logit-ranks of the members it was built from (16 q17 streams + goodpjw wide LM stack + goodpjw OOF bank), apply the weights to the
members' OOF (labels never used). Then score mixes with v15a."""
import sys, numpy as np, pandas as pd
from scipy.stats import rankdata, spearmanr
from sklearn.metrics import roc_auc_score
sys.path.insert(0, "src"); from features import folds
y = pd.read_csv("data/train.csv", usecols=["is_fraud"]).is_fraud.astype(int).values; F = folds(y)
lg = lambda r: np.log(r / (1 - r)); L = lambda v: lg((rankdata(v) - 0.5) / len(v))
Z = np.load("ext/q17/rank1_q17_streams.npz"); N = [str(s) for s in Z["stream_names"]]
XO = [L(Z["oof_" + n]) for n in N]; XT = [L(Z["test_" + n]) for n in N]
XO.append(L(np.load("ext/gstack/wide_lm_stack_nested.npy"))); XT.append(L(np.load("ext/gstack/wide_lm_stack_test.npy")))
man = pd.read_csv("ext/bank/manifest.csv")
for n in man.name: XO.append(L(np.load(f"ext/bank/oof_{n}.npy"))); XT.append(L(np.load(f"ext/bank/test_{n}.npy")))
XO, XT = np.column_stack(XO), np.column_stack(XT)
G = L(pd.read_csv("ext/gcv/submission_cv.csv").is_fraud.values)
one = lambda X: np.column_stack([X, np.ones(len(X))]); fm = lambda s: np.mean([roc_auc_score(y[b], s[b]) for _, b in F])
for k, cols in [("streams+wide", slice(0, 17)), ("streams+wide+bank", slice(None))]:
    b = np.linalg.lstsq(one(XT[:, cols]), G, rcond=None)[0]; r2 = 1 - ((G - one(XT[:, cols]) @ b) ** 2).mean() / G.var()
    rep = one(XO[:, cols]) @ b; print(f"replay {k:18s} ({XT[:, cols].shape[1]} members): R² {r2:.4f}  OOF fold-mean {fm(rep):.5f}  per-fold {[round(roc_auc_score(y[bb], rep[bb]), 5) for _, bb in F]}")
np.save("oof/gcv_replay_oof.npy", rep)
S = {"all": L(np.load("oof/stack_wide_plus_v3_mlm_qmap_q17_gp_gp2_qc_nb_g26_C0.03_oof.npy")), "sam2": L(pd.read_csv("ext/sameer2/oof.csv").nested_winner.values),
     "g12": L(np.load("ext/gstack/wide_lm_stack_nested.npy"))}
v15 = .25 * S["all"] + .25 * S["sam2"] + .5 * S["g12"]; print(f"v15a fold-mean {fm(v15):.5f}")
for w in (0.25, 0.5, 0.75): print(f"v15a {1-w:.2f} + gcv {w:.2f}: fold-mean {fm((1 - w) * v15 + w * L(rep)):.5f}")
vt = pd.read_csv("subs/v15a.csv"); print("test rank corr v15a vs gcv:", round(spearmanr(vt.is_fraud, G).correlation, 5), "| v9c vs gcv:", round(spearmanr(pd.read_csv(sorted(__import__('glob').glob('subs/v9c*.csv'))[0]).is_fraud, G).correlation, 5))
