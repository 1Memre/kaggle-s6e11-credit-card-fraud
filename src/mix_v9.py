"""Mixes of independent stacks in logit-rank space, CV per fold. Components: v6q (our stack + Q17 members), Sameer, goodpjw g12,
and Aman's 0.95370 anchor (its OOF is a label-free replay from the Q17 bundle)."""
import sys, numpy as np, pandas as pd
from scipy.stats import rankdata, spearmanr
from sklearn.metrics import roc_auc_score
sys.path.insert(0, "src"); from features import folds
y = pd.read_csv("data/train.csv", usecols=["is_fraud"]).is_fraud.astype(int).values; F = folds(y); ids = pd.read_csv("data/test.csv", usecols=["id"]).id.values
Zq = np.load("ext/q17/rank1_q17_streams.npz", allow_pickle=False)
S = {"v6": (np.load("oof/stack_wide_plus_v3_mlm_qmap_C0.01_oof.npy"), pd.read_csv("subs/stack_wide_plus_v3_mlm_qmap_C0.01.csv").is_fraud.values),
     "v6q": (np.load("oof/stack_wide_plus_v3_mlm_qmap_q17_C0.01_oof.npy"), np.load("oof/stack_wide_plus_v3_mlm_qmap_q17_C0.01_test.npy")),
     "sam": (pd.read_csv("ext/sameer/oof.csv").nested_winner.values, pd.read_csv("ext/sameer/submission.csv").is_fraud.values),
     "g12": (np.load("ext/gstack/wide_lm_stack_nested.npy").astype(float), np.load("ext/gstack/wide_lm_stack_test.npy").astype(float)),
     "anc": (Zq["oof_anchor_095370"].astype(float), Zq["test_anchor_095370"].astype(float))}
lg = lambda r: np.log(r / (1 - r)); rk = lambda v: lg((rankdata(v) - 0.5) / len(v))
print("anchor alone: fold-mean", round(np.mean([roc_auc_score(y[b], S["anc"][0][b]) for _, b in F]), 5))
d = lambda a, b: 1 - spearmanr(a, b).correlation
print(f"anchor vs v6q: OOF {d(S['anc'][0], S['v6q'][0]):.5f} test {d(S['anc'][1], S['v6q'][1]):.5f} | anchor vs g12: OOF {d(S['anc'][0], S['g12'][0]):.5f} test {d(S['anc'][1], S['g12'][1]):.5f}")
mixes = [("v8 (v6 .25 sam .25 g12 .5)", {"v6": .25, "sam": .25, "g12": .5}), ("v9a (v6q .25 sam .25 g12 .5)", {"v6q": .25, "sam": .25, "g12": .5}),
         ("v9b + anchor .25", {"v6q": .1875, "sam": .1875, "g12": .375, "anc": .25}), ("v9c + anchor .5", {"v6q": .125, "sam": .125, "g12": .25, "anc": .5})]
for name, ws in mixes:
    fm = [roc_auc_score(y[b], sum(w * rk(S[k][0][b]) for k, w in ws.items())) for _, b in F]
    mt = sum(w * rk(S[k][1]) for k, w in ws.items())
    print(f"{name:30s} fold-mean {np.mean(fm):.5f} per-fold {np.round(fm,5).tolist()}")
    pd.DataFrame({"id": ids, "is_fraud": 1 / (1 + np.exp(-mt))}).to_csv(f"subs/{name.split()[0]}.csv", index=False)
