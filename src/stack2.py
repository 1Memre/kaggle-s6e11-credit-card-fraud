"""Logistic stack v2 over seed-averaged model groups; reports per-fold mean (the fair comparison) and pooled AUC.
Usage: python src/stack2.py [C=1.0] [--drop=g1,g2]"""
import sys, glob, warnings, numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.linear_model import LogisticRegression
sys.path.insert(0, "src"); from features import *
warnings.filterwarnings("ignore")
opt = dict(a.split("=") for a in sys.argv[1:] if "=" in a and not a.startswith("--"))
C = float(opt.get("C", 1.0)); drop = next((a.split("=")[1].split(",") for a in sys.argv if a.startswith("--drop=")), [])
def g(pat): return sorted(p[len("oof/"):-len("_oof.npy")] for p in glob.glob(f"oof/{pat}_oof.npy"))
GROUPS = {
    "glmlgb": g("v2_glmlgb_l3_s*"), "glmlgb4": g("v2_glmlgb_l4_s0") + g("v2_glmlgb_l4_lr0.02_s0") + g("v2_glmlgb_l4_oi_s0"),
    "glm": g("v2_glm_s0"), "lgb4": g("v2_lgb_l4_s*"), "xgb2": g("v2_xgb_s*"),
    "lgbA": ["lgb_dte", "lgb_dte_s1", "lgb_dte_s2"], "xgbA": ["xgb_dte", "xgb_dte_s1", "xgb_dte_s2"],
    "catA": ["cat_dte", "cat_dte_s1", "cat_dte_s2"], "plrA": ["plr_s0", "plr_s1", "plr_s2"],
    "mlpA": ["mlp_dte_s0", "mlp_dte_s1", "mlp_dte_s2"],
}
GROUPS = {k: v for k, v in GROUPS.items() if v and k not in drop}
logit = lambda p: np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6)))
O = pd.DataFrame({k: logit(np.mean([np.load(f"oof/{n}_oof.npy") for n in v], 0)) for k, v in GROUPS.items()})
T = pd.DataFrame({k: logit(np.mean([np.load(f"oof/{n}_test.npy") for n in v], 0)) for k, v in GROUPS.items()})
y = pd.read_csv("data/train.csv", usecols=["is_fraud"]).is_fraud.astype(int).values
for k, v in GROUPS.items(): print(f"  {k:8s} ({len(v)} runs) AUC {roc_auc_score(y, O[k]):.5f}")
oof = np.zeros(len(y)); pt = np.zeros(len(T)); fa = []
for a, b in folds(y):
    mu, sd = O.iloc[a].mean(), O.iloc[a].std()
    m = LogisticRegression(C=C, max_iter=3000).fit((O.iloc[a] - mu) / sd, y[a])
    oof[b] = m.decision_function((O.iloc[b] - mu) / sd); pt += m.predict_proba((T - mu) / sd)[:, 1] / 5
    fa.append(roc_auc_score(y[b], oof[b]))
mu, sd = O.mean(), O.std()
full = LogisticRegression(C=C, max_iter=3000).fit((O - mu) / sd, y)
print("  weights:", dict(zip(O.columns, np.round(full.coef_[0], 3))))
print(f"stack2 per-fold {np.round(fa,5).tolist()}  fold-mean {np.mean(fa):.5f}  pooled {roc_auc_score(y, oof):.5f}")
ids = pd.read_csv("data/test.csv", usecols=["id"]).id
pd.DataFrame({"id": ids, "is_fraud": pt}).to_csv("subs/stack2.csv", index=False)
np.save("oof/stack2_oof.npy", oof); np.save("oof/stack2_test.npy", pt)
