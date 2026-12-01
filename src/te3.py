"""v3 encodings = v2 keys + leading-1-digit keys + 13 joint (pair) keys, out-of-fold TE (same scheme as te2),
plus value-count features (label-free) for every key. Cache: cache/te3_fold{f}.npz, cache/counts3.parquet, cache/keys3.npz"""
import sys, time, numpy as np, pandas as pd
from sklearn.model_selection import StratifiedKFold
sys.path.insert(0, "src"); from features import *; from te2 import build_keys, enc, FLOATS

def q10(s): return pd.qcut(s.rank(method="first"), 10, labels=False).astype(np.int64).values

def build_keys3(full):
    K = build_keys(full)
    for c in FLOATS:
        s = pd.Series(np.floor(full[c].values).astype(np.int64).astype(str))
        K[f"l1_{c}"] = (s.str.len() * 10 + s.str[0].astype(int)).values.astype(np.int64)
    cat = lambda c: pd.Categorical(full[c]).codes.astype(np.int64)
    ex = lambda c: np.rint(full[c].values.astype(float) * 100).astype(np.int64)
    q = {c: q10(full[c]) for c in ["amount_usd", "velocity_score", "merchant_risk_score", "hours_since_last_txn"]}
    pair = lambda a, b: a * 1_000_000 + b
    J = {"j_category_risk": pair(cat("merchant_category"), ex("merchant_risk_score")),
         "j_foreign_ip": pair(ex("is_foreign_transaction"), ex("ip_country_mismatch")),
         "j_category_amount": pair(cat("merchant_category"), q["amount_usd"]),
         "j_txn_velocity": pair(ex("txn_count_last_24h"), q["velocity_score"]),
         "j_category_age": pair(cat("merchant_category"), ex("customer_age")),
         "j_amount_risk": pair(q["amount_usd"], q["merchant_risk_score"]),
         "j_hours_velocity": pair(q["hours_since_last_txn"], q["velocity_score"]),
         "j_auth_cvv": pair(cat("auth_method"), ex("cvv_retry_count")),
         "j_auth_category": pair(cat("auth_method"), cat("merchant_category")),
         "j_channel_device": pair(cat("channel"), cat("device_type")),
         "j_new_category": pair(ex("is_new_merchant"), cat("merchant_category")),
         "j_vpn_ip": pair(ex("used_vpn"), ex("ip_country_mismatch")),
         "j_cvv_txn": pair(ex("cvv_retry_count"), ex("txn_count_last_24h"))}
    K.update(J); return K

def build(smooth=100):
    tr, te, y, _ = load(); n = len(tr)
    K = build_keys3(pd.concat([tr, te], ignore_index=True)); names = list(K); print(len(names), "keys")
    np.savez("cache/keys3.npz", **K)
    pd.DataFrame({f"cnt_{k}": pd.Series(v).map(pd.Series(v).value_counts()).values.astype(np.float32)
                  for k, v in K.items() if not k.startswith("v_") or k[2:] in FLOATS}).to_parquet("cache/counts3.parquet")
    for f, (a, b) in enumerate(folds(y)):
        t0 = time.time(); prior = y[a].mean()
        A = np.zeros((len(a), len(names)), np.float32); B = np.zeros((len(b), len(names)), np.float32); T = np.zeros((len(te), len(names)), np.float32)
        inner = list(StratifiedKFold(5, shuffle=True, random_state=SEED + 10 + f).split(np.zeros(len(a)), y[a]))
        for j, nm in enumerate(names):
            ktr, kte = K[nm][:n], K[nm][n:]; ka = ktr[a]
            for ia, ib in inner: A[ib, j] = enc(ka[ia], y[a][ia], ka[ib], prior, smooth)
            B[:, j] = enc(ka, y[a], ktr[b], prior, smooth); T[:, j] = enc(ka, y[a], kte, prior, smooth)
        np.savez(f"cache/te3_fold{f}.npz", A=A, B=B, T=T, names=np.array(names))
        print(f"fold {f} cached ({time.time()-t0:.0f}s)", flush=True)

def load_fold(f):
    z = np.load(f"cache/te3_fold{f}.npz"); names = [f"te_{n}" for n in z["names"]]
    return tuple(pd.DataFrame(z[k], columns=names) for k in ("A", "B", "T"))

if __name__ == "__main__":
    build()
