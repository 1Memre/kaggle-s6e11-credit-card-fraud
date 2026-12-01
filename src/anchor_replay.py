"""Honest OOF for the public 0.95370 file: regress its test logit-ranks on the test logit-ranks of its 16 bundle streams (+ goodpjw wide stack),
then apply the same weights to the streams' OOF (labels never used -> unbiased OOF AUC). Compare with the OOF Aman shipped, and re-score v9 mixes."""
import sys, numpy as np, pandas as pd
from scipy.stats import rankdata, spearmanr
from sklearn.metrics import roc_auc_score
sys.path.insert(0, "src"); from features import folds
y = pd.read_csv("data/train.csv", usecols=["is_fraud"]).is_fraud.astype(int).values; F = folds(y); ids = pd.read_csv("data/test.csv", usecols=["id"]).id.values
lg = lambda r: np.log(r / (1 - r)); L = lambda v: lg((rankdata(v) - 0.5) / len(v))
Z = np.load("ext/q17/rank1_q17_streams.npz", allow_pickle=False); N = [str(s) for s in Z["stream_names"]]
XO = np.column_stack([L(Z["oof_" + n]) for n in N]); XT = np.column_stack([L(Z["test_" + n]) for n in N]); AT = L(Z["test_anchor_095370"])
WO = L(np.load("ext/gstack/wide_lm_stack_nested.npy")); WT = L(np.load("ext/gstack/wide_lm_stack_test.npy"))
one = lambda X: np.column_stack([X, np.ones(len(X))])
fm = lambda s: np.mean([roc_auc_score(y[b], s[b]) for _, b in F])
for name, T_, O_ in [("16 streams", XT, XO), ("16 streams + wide stack", np.column_stack([XT, WT]), np.column_stack([XO, WO]))]:
    b = np.linalg.lstsq(one(T_), AT, rcond=None)[0]; r2 = 1 - ((AT - one(T_) @ b) ** 2).mean() / AT.var()
    rep = one(O_) @ b; print(f"replay on {name:26s}: R² {r2:.4f}  OOF fold-mean {fm(rep):.5f}")
shipped = Z["oof_anchor_095370"].astype(float)
print(f"anchor OOF as shipped by Aman: fold-mean {fm(shipped):.5f} | rank corr with honest replay {spearmanr(shipped, rep).correlation:.4f}")
np.save("oof/anchor_replay_oof.npy", rep)
v6q = L(np.load("oof/stack_wide_plus_v3_mlm_qmap_q17_C0.01_oof.npy")); sam = L(pd.read_csv("ext/sameer/oof.csv").nested_winner.values)
v9a = .25 * v6q + .25 * sam + .5 * WO
print(f"v9a (no anchor)         fold-mean {fm(v9a):.5f}")
for w in (0.25, 0.5):
    print(f"v9a + anchor {w:.2f} (honest replay)  fold-mean {fm((1 - w) * v9a + w * L(rep)):.5f} | (shipped OOF) {fm((1 - w) * v9a + w * L(shipped)):.5f}")
