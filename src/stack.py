"""Level-2 stacking on OOF predictions, evaluated with the SAME 5 folds.
Usage: python src/stack.py lr|lgb [--raw]   (--raw: also give the L2 a few original features)"""
import sys, warnings, numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.linear_model import LogisticRegression
sys.path.insert(0, "src"); from features import *
warnings.filterwarnings("ignore")
kind = sys.argv[1]; use_raw = "--raw" in sys.argv

GROUPS = {  # seeds averaged in probability space
    "lgbA": ["lgb_dte", "lgb_dte_s1", "lgb_dte_s2"], "xgbA": ["xgb_dte", "xgb_dte_s1", "xgb_dte_s2"],
    "catA": ["cat_dte", "cat_dte_s1", "cat_dte_s2"], "plrA": ["plr_s0", "plr_s1", "plr_s2"],
    "mlpA": ["mlp_dte_s0", "mlp_dte_s1", "mlp_dte_s2"],
    "lgb_old": ["lgb"], "xgb_old": ["xgb"], "cat_old": ["cat"], "mlp_old": ["mlp_s0", "mlp_s1", "mlp_s2"],
}
logit = lambda p: np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6)))
O = pd.DataFrame({g: logit(np.mean([np.load(f"oof/{n}_oof.npy") for n in ns], 0)) for g, ns in GROUPS.items()})
T = pd.DataFrame({g: logit(np.mean([np.load(f"oof/{n}_test.npy") for n in ns], 0)) for g, ns in GROUPS.items()})
tr, te, y, _ = load()
if use_raw:
    RAW = ["cvv_retry_count", "merchant_risk_score", "velocity_score", "customer_age", "txn_count_last_24h", "amount_usd"]
    for c in RAW: O[c] = tr[c].values; T[c] = te[c].values
    for c in ["auth_method", "merchant_category", "channel"]:
        codes = {v: i for i, v in enumerate(sorted(pd.concat([tr[c], te[c]]).unique()))}
        O[c] = tr[c].map(codes).values; T[c] = te[c].map(codes).values

for g in GROUPS: print(f"  {g:8s} L1 AUC {roc_auc_score(y, O[g]):.5f}")
oof = np.zeros(len(y)); pt = np.zeros(len(T))
for f, (a, b) in enumerate(folds(y)):
    if kind == "lr":
        mu, sd = O.iloc[a].mean(), O.iloc[a].std()
        m = LogisticRegression(C=float(dict(a.split("=") for a in sys.argv if a.startswith("C=")).get("C", 1.0)) if any(a.startswith("C=") for a in sys.argv) else 1.0, max_iter=2000)
        m.fit((O.iloc[a] - mu) / sd, y[a]); oof[b] = m.predict_proba((O.iloc[b] - mu) / sd)[:, 1]; pt += m.predict_proba((T - mu) / sd)[:, 1] / 5
        if f == 0: print("  LR coefs:", dict(zip(O.columns, np.round(m.coef_[0], 3))))
    else:
        import lightgbm as lgb
        m = lgb.LGBMClassifier(objective="binary", learning_rate=0.02, num_leaves=4, max_depth=2, min_child_samples=500,
                               subsample=0.8, subsample_freq=1, colsample_bytree=0.8, reg_lambda=10, n_estimators=5000, verbose=-1)
        m.fit(O.iloc[a], y[a], eval_set=[(O.iloc[b], y[b])], eval_metric="auc", callbacks=[lgb.early_stopping(200, verbose=False)])
        oof[b] = m.predict_proba(O.iloc[b])[:, 1]; pt += m.predict_proba(T)[:, 1] / 5
name = f"stack_{kind}{'_raw' if use_raw else ''}"
print(f"{name} CV AUC: {roc_auc_score(y, oof):.5f}")
np.save(f"oof/{name}_oof.npy", oof); np.save(f"oof/{name}_test.npy", pt)
pd.DataFrame({"id": te["id"], "is_fraud": pt}).to_csv(f"subs/{name}.csv", index=False)
