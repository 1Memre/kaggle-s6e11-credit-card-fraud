"""Wider out-of-fold target encoding (v2): every column's exact value + digit keys for float columns.
Keys per float column: cents, int(x), int(x/10), int(10x) (2-decimal cols only), leading-2-digits+length.
Outer fold f: train-part rows get inner-5-fold OOF encodings; val/test rows use the full train part.
Cache: cache/te2_fold{f}.npz (A=train part, B=val, T=test)."""
import sys, time, numpy as np, pandas as pd
from sklearn.model_selection import StratifiedKFold
sys.path.insert(0, "src"); from features import *

FLOATS = {"amount_usd": 2, "hours_since_last_txn": 2, "distance_from_home_km": 2, "account_balance_usd": 2,
          "velocity_score": 1, "merchant_risk_score": 1}

def build_keys(full):
    K = {}
    for c in NUMS + BOOLS:
        K[f"v_{c}"] = np.rint(full[c].values.astype(float) * 100).astype(np.int64)
    for c in CAT_STR:
        K[f"v_{c}"] = pd.Categorical(full[c]).codes.astype(np.int64)
    for c, nd in FLOATS.items():
        k = np.rint(full[c].values * 10 ** nd).astype(np.int64)
        whole = k // 10 ** nd
        K[f"cents_{c}"] = k % 10 ** nd
        K[f"int_{c}"] = whole
        K[f"ten_{c}"] = whole // 10
        if nd == 2: K[f"dec_{c}"] = k // 10
        s = pd.Series(whole.astype(str))
        K[f"lead_{c}"] = (s.str.len() * 1000 + s.str[:2].astype(int)).values.astype(np.int64)
    return K

def enc(kf, yf, ka, prior, smooth):
    s = pd.DataFrame({"k": kf, "y": yf}).groupby("k")["y"].agg(["sum", "count"])
    e = (s["sum"] + prior * smooth) / (s["count"] + smooth)
    return pd.Series(ka).map(e).fillna(prior).values.astype(np.float32)

def build(smooth=100):
    tr, te, y, _ = load(); n = len(tr)
    K = build_keys(pd.concat([tr, te], ignore_index=True)); names = list(K)
    print(len(names), "keys")
    for f, (a, b) in enumerate(folds(y)):
        t0 = time.time(); prior = y[a].mean()
        A = np.zeros((len(a), len(names)), np.float32); B = np.zeros((len(b), len(names)), np.float32)
        T = np.zeros((len(te), len(names)), np.float32)
        inner = list(StratifiedKFold(5, shuffle=True, random_state=SEED + 10 + f).split(np.zeros(len(a)), y[a]))
        for j, nm in enumerate(names):
            ktr, kte = K[nm][:n], K[nm][n:]; ka = ktr[a]
            for ia, ib in inner: A[ib, j] = enc(ka[ia], y[a][ia], ka[ib], prior, smooth)
            B[:, j] = enc(ka, y[a], ktr[b], prior, smooth); T[:, j] = enc(ka, y[a], kte, prior, smooth)
        np.savez(f"cache/te2_fold{f}.npz", A=A, B=B, T=T, names=np.array(names))
        print(f"fold {f} cached ({time.time()-t0:.0f}s)", flush=True)
    raw_cents = {f"rc_{c}": (np.rint(pd.concat([tr, te])[c].values * 10 ** nd).astype(np.int64) % 10 ** nd) for c, nd in FLOATS.items()}
    pd.DataFrame(raw_cents).to_parquet("cache/raw_cents.parquet")

def load_fold(f):
    z = np.load(f"cache/te2_fold{f}.npz"); names = [f"te_{n}" for n in z["names"]]
    return tuple(pd.DataFrame(z[k], columns=names) for k in ("A", "B", "T"))

if __name__ == "__main__":
    build()
