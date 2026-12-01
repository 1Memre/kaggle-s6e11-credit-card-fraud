"""In-fold target encoding of numeric value parts (integer part, 2-digit decimal part, exact value).
For each outer fold f: train-part rows get inner-5-fold OOF encodings; val + test rows get encodings fit on the full train part.
Cached to cache/dte_fold{f}.npz so every model reuses identical features."""
import sys, time, numpy as np, pandas as pd
from sklearn.model_selection import StratifiedKFold
sys.path.insert(0, "src"); from features import *

FLOATS = ["amount_usd", "hours_since_last_txn", "distance_from_home_km", "account_balance_usd", "velocity_score", "merchant_risk_score"]
INTS = ["txn_count_last_24h", "card_age_months", "customer_age", "cvv_retry_count", "time_of_day_hour", "day_of_week", "prior_disputes"]

def keys(df):
    k = {}
    for c in FLOATS:
        cents = np.rint(df[c].values * 100).astype(np.int64)
        k[f"{c}_int"] = cents // 100
        k[f"{c}_dec"] = cents % 100
        k[f"{c}_exact"] = cents
    for c in INTS:
        k[f"{c}_exact"] = df[c].values.astype(np.int64)
    return k

def enc(key_fit, y_fit, key_apply, prior, smooth):
    s = pd.DataFrame({"k": key_fit, "y": y_fit}).groupby("k")["y"].agg(["sum", "count"])
    e = (s["sum"] + prior * smooth) / (s["count"] + smooth)
    return pd.Series(key_apply).map(e).fillna(prior).values.astype(np.float32)

def build(smooth=100):
    tr, te, y, _ = load()
    Ktr, Kte = keys(tr), keys(te); names = list(Ktr)
    for f, (a, b) in enumerate(folds(y)):
        t0 = time.time(); prior = y[a].mean()
        A = np.zeros((len(a), len(names)), np.float32); B = np.zeros((len(b), len(names)), np.float32); T = np.zeros((len(te), len(names)), np.float32)
        inner = list(StratifiedKFold(5, shuffle=True, random_state=SEED + 10 + f).split(np.zeros(len(a)), y[a]))
        for j, n in enumerate(names):
            ka = Ktr[n][a]
            for ia, ib in inner: A[ib, j] = enc(ka[ia], y[a][ia], ka[ib], prior, smooth)
            B[:, j] = enc(ka, y[a], Ktr[n][b], prior, smooth); T[:, j] = enc(ka, y[a], Kte[n], prior, smooth)
        np.savez(f"cache/dte_fold{f}.npz", A=A, B=B, T=T, names=np.array(names))
        print(f"fold {f} cached ({time.time()-t0:.0f}s)", flush=True)

def load_fold(f):
    z = np.load(f"cache/dte_fold{f}.npz")
    names = [f"{n}_te" for n in z["names"]]
    return (pd.DataFrame(z["A"], columns=names), pd.DataFrame(z["B"], columns=names), pd.DataFrame(z["T"], columns=names))

if __name__ == "__main__":
    build()
