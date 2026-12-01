"""Shared feature pipeline. All models use the same folds (FOLDS) so OOF preds are comparable."""
import numpy as np, pandas as pd, os
from sklearn.model_selection import StratifiedKFold

SEED = 42
CAT_STR = ["merchant_category", "card_type", "auth_method", "channel", "device_type"]
BOOLS = ["is_foreign_transaction", "is_new_merchant", "used_vpn", "ip_country_mismatch",
         "billing_shipping_mismatch", "is_ai_generated_scam_attempt"]
NUMS = ["amount_usd", "hours_since_last_txn", "txn_count_last_24h", "distance_from_home_km",
        "card_age_months", "customer_age", "account_balance_usd", "cvv_retry_count", "velocity_score",
        "time_of_day_hour", "day_of_week", "merchant_risk_score", "prior_disputes"]

def load():
    tr = pd.read_csv("data/train.csv"); te = pd.read_csv("data/test.csv")
    y = tr.pop("is_fraud").astype(int).values
    orig = None
    if os.path.exists("data/original.csv"):  # original dataset (ids negative)
        orig = pd.read_csv("data/original.csv")
    ds = (tr, te) if orig is None else (tr, te, orig)
    for d in ds:
        for c in CAT_STR: d[c] = d[c].astype(str)
        for c in BOOLS: d[c] = d[c].astype(str).str.lower().eq("true").astype(int)
    return tr, te, y, orig

def folds(y, n=5):
    return list(StratifiedKFold(n, shuffle=True, random_state=SEED).split(np.zeros(len(y)), y))

def add_basic(df):
    df = df.copy()
    df["risk_flags"] = df[BOOLS].sum(axis=1) + (df["cvv_retry_count"] > 0) + (df["auth_method"] == "No Authentication")
    df["amt_to_bal"] = df["amount_usd"] / (df["account_balance_usd"] + 1)
    df["amt_log"] = np.log1p(df["amount_usd"])
    df["txn_per_hour"] = df["txn_count_last_24h"] / (df["hours_since_last_txn"] + 0.1)
    df["velocity_x_risk"] = df["velocity_score"] * df["merchant_risk_score"]
    df["amt_cents"] = (df["amount_usd"] * 100).round().astype(int) % 100
    df["night"] = df["time_of_day_hour"].isin([0, 1, 2, 3, 4, 5]).astype(int)
    return df

def add_freq(tr, te, cols):
    tr, te = tr.copy(), te.copy()
    for c in cols:
        vc = pd.concat([tr[c], te[c]]).value_counts()
        tr[f"{c}_freq"] = tr[c].map(vc).values; te[f"{c}_freq"] = te[c].map(vc).values
    return tr, te

def to_category(tr, te, cols):
    tr, te = tr.copy(), te.copy()
    for c in cols:
        dt = pd.CategoricalDtype(sorted(pd.concat([tr[c], te[c]]).astype(str).unique()))
        tr[c] = tr[c].astype(str).astype(dt); te[c] = te[c].astype(str).astype(dt)
    return tr, te

def te_fold(tr_col, y_tr, ap_col, smooth=20, prior=None):
    """Smoothed target mean of tr_col, applied to ap_col."""
    prior = y_tr.mean() if prior is None else prior
    g = pd.DataFrame({"k": tr_col.values, "y": y_tr}).groupby("k")["y"].agg(["sum", "count"])
    enc = (g["sum"] + prior * smooth) / (g["count"] + smooth)
    return ap_col.map(enc).fillna(prior).values.astype(float)

def combo(df, cols):
    return df[cols].astype(str).agg("_".join, axis=1)

def split_orig(orig):
    """Returns (X_orig, y_orig) or (None, None)."""
    if orig is None: return None, None
    o = orig.copy(); yo = o.pop("is_fraud").astype(int).values
    return o, yo

def add_orig_te(tr, te, orig, cols, smooth=10):
    """For each col: smoothed fraud rate of that value in ORIGINAL data (no leakage: orig is separate)."""
    tr, te = tr.copy(), te.copy()
    prior = orig["is_fraud"].mean()
    for c in cols:
        g = orig.groupby(c)["is_fraud"].agg(["sum", "count"])
        enc = (g["sum"] + prior * smooth) / (g["count"] + smooth)
        cnt = g["count"]
        for d in (tr, te):
            d[f"{c}_oTE"] = d[c].map(enc).fillna(prior).astype(float).values
            d[f"{c}_oCnt"] = d[c].map(cnt).fillna(0).astype(float).values
    return tr, te
