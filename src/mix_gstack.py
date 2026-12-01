"""CV-test: average our v6 stack with goodpjw2008's independently built wide LM stack (nested OOF, 201 members).
Mixing in logit-rank space; per-fold AUC (the fair comparison)."""
import sys, numpy as np, pandas as pd
from scipy.stats import rankdata, spearmanr
from sklearn.metrics import roc_auc_score
sys.path.insert(0, "src"); from features import folds
y = pd.read_csv("data/train.csv", usecols=["is_fraud"]).is_fraud.astype(int).values; F = folds(y)
g_oof = np.load("ext/gstack/wide_lm_stack_nested.npy").astype(np.float64); g_test = np.load("ext/gstack/wide_lm_stack_test.npy").astype(np.float64)
print("goodpjw OOF", g_oof.shape, "nan", int(np.isnan(g_oof).sum()), "| test", g_test.shape, "range", g_test.min().round(4), g_test.max().round(4))
v_oof = np.load("oof/stack_wide_plus_v3_mlm_qmap_C0.01_oof.npy"); v_test = pd.read_csv("subs/stack_wide_plus_v3_mlm_qmap_C0.01.csv").is_fraud.values
lg = lambda r: np.log(r / (1 - r)); rk = lambda v: lg((rankdata(v) - 0.5) / len(v))
pf = lambda s: [roc_auc_score(y[b], s[b]) for _, b in F]
print("goodpjw stack alone: per-fold", np.round(pf(g_oof), 5).tolist(), "fold-mean", round(np.mean(pf(g_oof)), 5))
print("v6 alone:            per-fold", np.round(pf(v_oof), 5).tolist(), "fold-mean", round(np.mean(pf(v_oof)), 5))
print("1-rankcorr  OOF:", round(1 - spearmanr(v_oof, g_oof).correlation, 5), " test:", round(1 - spearmanr(v_test, g_test).correlation, 5))
best = None
for al in (0.3, 0.5, 0.7):
    fm = []
    for _, b in F: fm.append(roc_auc_score(y[b], (1 - al) * rk(v_oof[b]) + al * rk(g_oof[b])))
    print(f"mix v6 {1-al:.1f} / goodpjw {al:.1f}: per-fold {np.round(fm,5).tolist()} fold-mean {np.mean(fm):.5f}")
    mt = (1 - al) * rk(v_test) + al * rk(g_test)
    pd.DataFrame({"id": pd.read_csv("data/test.csv", usecols=["id"]).id, "is_fraud": 1 / (1 + np.exp(-mt))}).to_csv(f"subs/v7_mix_g{al}.csv", index=False)
