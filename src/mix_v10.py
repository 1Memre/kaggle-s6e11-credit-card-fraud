"""v9a-style mix with the new queyrusi members (--qc stack) and Sameer's updated stack. Usage: python src/mix_v10.py"""
import sys, numpy as np, pandas as pd
from scipy.stats import rankdata, spearmanr
from sklearn.metrics import roc_auc_score
sys.path.insert(0, "src"); from features import folds
y = pd.read_csv("data/train.csv", usecols=["is_fraud"]).is_fraud.astype(int).values; F = folds(y); ids = pd.read_csv("data/test.csv", usecols=["id"]).id.values
L = lambda n: (np.load(f"oof/{n}_oof.npy"), np.load(f"oof/{n}_test.npy"))
S = {"v6q": L("stack_wide_plus_v3_mlm_qmap_q17_C0.01"), "v6qc": L("stack_wide_plus_v3_mlm_qmap_q17_qc_C0.01"), "v6gp": L("stack_wide_plus_v3_mlm_qmap_q17_gp_C0.01"), "v6gp2": L("stack_wide_plus_v3_mlm_qmap_q17_gp2_C0.01"), "all01": L("stack_wide_plus_v3_mlm_qmap_q17_gp_gp2_qc_C0.01"), "all03": L("stack_wide_plus_v3_mlm_qmap_q17_gp_gp2_qc_C0.03"), "alltl": L("stack_wide_plus_v3_mlm_qmap_q17_tl_gp_gp2_qc_C0.03"), "nb03": L("stack_wide_plus_v3_mlm_qmap_q17_gp_gp2_qc_nb_g26_C0.03"),
     "sam": (pd.read_csv("ext/sameer/oof.csv").nested_winner.values, pd.read_csv("ext/sameer/submission.csv").is_fraud.values),
     "sam2": (pd.read_csv("ext/sameer2/oof.csv").nested_winner.values, pd.read_csv("ext/sameer2/submission.csv").is_fraud.values),
     "g12": (np.load("ext/gstack/wide_lm_stack_nested.npy").astype(float), np.load("ext/gstack/wide_lm_stack_test.npy").astype(float))}
lg = lambda r: np.log(r / (1 - r)); rk = lambda v: lg((rankdata(v) - 0.5) / len(v))
mixes = [("v9a", {"v6q": .25, "sam": .25, "g12": .5}), ("v10a", {"v6qc": .25, "sam2": .25, "g12": .5}),
         ("v10b", {"v6qc": .25, "sam": .25, "g12": .5}), ("v10c", {"v6qc": .35, "sam2": .15, "g12": .5}), ("v11a", {"v6gp": .25, "sam2": .25, "g12": .5}), ("v11b", {"v6gp": .35, "sam2": .15, "g12": .5}), ("v12a", {"v6gp2": .25, "sam2": .25, "g12": .5}), ("v12b", {"v6gp2": .35, "sam2": .15, "g12": .5}), ("v12c", {"v6gp2": .5, "g12": .5}), ("v13a", {"all03": .25, "sam2": .25, "g12": .5}), ("v13b", {"all01": .25, "sam2": .25, "g12": .5}), ("v14a", {"alltl": .25, "sam2": .25, "g12": .5}), ("v14b", {"alltl": .35, "sam2": .15, "g12": .5}), ("v15a", {"nb03": .25, "sam2": .25, "g12": .5}), ("v15b", {"nb03": .35, "sam2": .15, "g12": .5}), ("v15c", {"nb03": .4, "sam2": .2, "g12": .4})]
base = None
for name, ws in mixes:
    fm = [roc_auc_score(y[b], sum(w * rk(S[k][0][b]) for k, w in ws.items())) for _, b in F]
    mt = sum(w * rk(S[k][1]) for k, w in ws.items()); base = fm if base is None else base
    better = sum(f > g for f, g in zip(fm, base))
    print(f"{name:6s} fold-mean {np.mean(fm):.5f} per-fold {np.round(fm,5).tolist()} better-than-v9a {better}/5")
    pd.DataFrame({"id": ids, "is_fraud": 1 / (1 + np.exp(-mt))}).to_csv(f"subs/{name}.csv", index=False)
