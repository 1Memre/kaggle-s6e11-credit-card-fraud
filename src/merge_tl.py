"""Merge the Kaggle GPT-2 target-last outputs (ext/tl/: tl_oof_f{k}.npy + tl_test_f{k}.npy, or tl_oof.npy + tl_test.npy)
into oof/tl_oof.npy and oof/tl_test.npy, then report fold AUCs and correlation with the target-first LMs.
Afterwards: python src/stack_wide.py C=0.01 --plus --v3 --mlm --qmap --q17 --tl"""
import os, sys, numpy as np, pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score
sys.path.insert(0, "src"); from features import folds
PFX = sys.argv[1] if len(sys.argv) > 1 else "tl"   # "tl" (GPT-2 target-last) or "gp" (GenPure)
y = pd.read_csv("data/train.csv", usecols=["is_fraud"]).is_fraud.astype(int).values; F = folds(y); D = f"ext/{PFX}"
if os.path.exists(f"{D}/{PFX}_oof.npy"):
    oof, tst = np.load(f"{D}/{PFX}_oof.npy").astype(float), np.load(f"{D}/{PFX}_test.npy").astype(float); have = list(range(5))
else:
    oof = np.full(len(y), np.nan); tst = []; have = []
    for k, (_, b) in enumerate(F):
        if os.path.exists(f"{D}/{PFX}_oof_f{k}.npy"):
            oof[b] = np.load(f"{D}/{PFX}_oof_f{k}.npy"); tst.append(np.load(f"{D}/{PFX}_test_f{k}.npy")); have.append(k)
    tst = np.mean(tst, 0)
print("folds available:", have)
for k in have: print(f"  fold {k}: AUC {roc_auc_score(y[F[k][1]], oof[F[k][1]]):.5f}")
m = ~np.isnan(oof)
print("corr with masaya GPT-2 (target-first):", round(spearmanr(oof[m], np.load("ext/gpt2/oof.npy")[m]).correlation, 4),
      "| with megayak LM:", round(spearmanr(oof[m], np.load("ext/mlm/lm_oof.npy")[m]).correlation, 4))
if len(have) == 5:
    np.save(f"oof/{PFX}_oof.npy", oof); np.save(f"oof/{PFX}_test.npy", tst); print(f"saved oof/{PFX}_oof.npy, oof/{PFX}_test.npy")
