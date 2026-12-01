"""Near-duplicate rows: rows sharing several EXACT float values (and categoricals). For validation fold f, look up training-fold rows with
the same key; report how many rows have such a twin and how the twins' fraud rate relates to the row's label (honest: other folds only)."""
import sys, numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score
sys.path.insert(0, "src"); from features import folds
tr = pd.read_csv("data/train.csv", dtype=str); y = tr.is_fraud.astype(float).astype(int).values; F = folds(y); n = len(y)
te = pd.read_csv("data/test.csv", dtype=str)
FL = ["amount_usd", "hours_since_last_txn", "distance_from_home_km", "account_balance_usd", "velocity_score", "merchant_risk_score"]
cats = ["merchant_category", "card_type", "auth_method", "channel", "device_type"]
keys = {"amt+bal": ["amount_usd", "account_balance_usd"], "amt+hrs+dist": ["amount_usd", "hours_since_last_txn", "distance_from_home_km"],
        "bal+hrs+risk": ["account_balance_usd", "hours_since_last_txn", "merchant_risk_score"], "4floats": FL[:4], "amt+bal+cats": ["amount_usd", "account_balance_usd"] + cats,
        "hrs+vel+risk+cats": ["hours_since_last_txn", "velocity_score", "merchant_risk_score"] + cats}
for kn, cols in keys.items():
    k = tr[cols].agg("|".join, axis=1).values; kt = te[cols].agg("|".join, axis=1)
    rate = np.full(n, np.nan); cnt = np.zeros(n)
    for a, b in F:
        d = pd.DataFrame({"k": k[a], "y": y[a]}).groupby("k")["y"].agg(["mean", "count"])
        mm = pd.Series(k[b]).map(d["mean"]); cc = pd.Series(k[b]).map(d["count"]).fillna(0)
        rate[b] = mm.values; cnt[b] = cc.values
    has = cnt > 0; test_has = kt.isin(set(k)).mean()
    msg = f"{kn:18s} train rows with a twin in other folds: {has.mean():.4f}  test rows with a train twin: {test_has:.4f}"
    if has.sum() > 1000 and y[has].sum() > 20: msg += f"  | among them: fraud {y[has].mean():.4f}, AUC(twin rate) {roc_auc_score(y[has], rate[has]):.4f}"
    print(msg, flush=True)
