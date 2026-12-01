"""More neighbour definitions for honest smoothing (same-fold neighbours, nested lambda), on top of v21-style hours smoothing.
Keys built from parts of numbers (integer part, decimals, first decimal digit, last digit) and pairs with categoricals."""
import sys, numpy as np, pandas as pd
exec(open("src/nbr_smooth.py").read().split('base = fm(s[:n])')[0])
base = fm(s[:n]); fold = np.zeros(n, int)
for k, (_, b) in enumerate(F): fold[b] = k
raw = pd.concat([pd.read_csv("data/train.csv", dtype=str), pd.read_csv("data/test.csv", dtype=str)], ignore_index=True)
def smooth(st, kv, lam, k=1):
    g = pd.factorize(pd.Series(kv[:n]).astype(str) + "#" + pd.Series(fold).astype(str))[0]; cnt = np.bincount(g); sm = np.bincount(g, weights=st)
    mean_ex = np.where(cnt[g] > 1, (sm[g] - st) / np.maximum(cnt[g] - 1, 1), st)
    return st + lam * (cnt[g] - 1) / (cnt[g] - 1 + k) * (mean_ex - st)
lams = (0.0, 0.05, 0.1, 0.15, 0.2, 0.3)
def nested(fn, cur):
    A = np.array([fm(fn(l)) for l in lams]); nest = [A[np.argmax(np.delete(A, f, 1).mean(1)), f] for f in range(5)]
    return np.mean(nest), sum(np.array(nest) > cur), [lams[np.argmax(np.delete(A, f, 1).mean(1))] for f in range(5)]
st0 = smooth(s[:n], raw["hours_since_last_txn"].values, 0.1); cur = fm(st0); print("v18a", base.mean().round(5), "| v21 (hours)", cur.mean().round(5))
FL = ["amount_usd", "hours_since_last_txn", "distance_from_home_km", "account_balance_usd", "velocity_score", "merchant_risk_score"]
K = {}
for c in FL:
    v = raw[c]; ip = v.str.split(".").str[0]; dp = v.str.split(".").str[1].fillna("")
    K[f"{c}:int"] = ip.values; K[f"{c}:dec"] = dp.values; K[f"{c}:dec1"] = dp.str[:1].values; K[f"{c}:last"] = v.str[-1].values
for cat in ["merchant_category", "channel", "auth_method", "device_type", "card_type"]:
    K[f"hours+{cat}"] = (raw["hours_since_last_txn"] + "|" + raw[cat]).values
K["hours:dec+velocity:dec"] = (raw["hours_since_last_txn"].str.split(".").str[1].fillna("") + "|" + raw["velocity_score"].str.split(".").str[1].fillna("")).values
res = []
for kn, kv in K.items():
    m, b5, p = nested(lambda l: smooth(st0, kv, l), cur); res.append((m, kn, b5, p))
for m, kn, b5, p in sorted(res, reverse=True)[:10]: print(f"{kn:32s} nested {m:.5f} (v21 {cur.mean():.5f}) better {b5}/5 picks {p}")
