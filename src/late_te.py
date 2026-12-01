"""Late target encoding: blend the final v22 logit with the smoothed fraud rate (logit) of its exact-value group, the rate computed
from the OTHER folds' labels only (honest; the stack itself was fitted on those labels). s' = s + lam*(logit(TE_g) - logit(prior)).
Nested lambda per key; greedy over keys."""
import numpy as np, pandas as pd
src = open("src/nbr_smooth3.py").read(); exec(src.split("st0 = smooth(")[0])
st = smooth(smooth(s[:n], raw["hours_since_last_txn"].values, 0.1), raw["account_balance_usd"].str.split(".").str[0].values, 0.1)
cur = fm(st); print("v22 (CV)", cur.mean().round(5), flush=True)
lg2 = lambda p: np.log(p / (1 - p))
def late_te(kv, m=100):
    out = np.zeros(n); kv = pd.Series(kv[:n]).astype(str).values
    for f, (a, b) in enumerate(F):
        prior = y[a].mean(); d = pd.DataFrame({"k": kv[a], "y": y[a]}).groupby("k")["y"].agg(["sum", "count"])
        te = ((d["sum"] + prior * m) / (d["count"] + m)); out[b] = lg2(pd.Series(kv[b]).map(te).fillna(prior).values) - lg2(prior)
    return out
K = {c: raw[c].values for c in raw.columns if c not in ("id", "is_fraud")}
for c in ["amount_usd", "hours_since_last_txn", "distance_from_home_km", "account_balance_usd", "velocity_score", "merchant_risk_score"]:
    K[f"{c}:int"] = raw[c].str.split(".").str[0].values; K[f"{c}:dec"] = raw[c].str.split(".").str[1].fillna("").values
lamsL = (-0.1, -0.05, 0.0, 0.05, 0.1, 0.2)
res = []
for kn, kv in K.items():
    T = late_te(kv); A = np.array([fm(st + l * T) for l in lamsL]); nest = [A[np.argmax(np.delete(A, f, 1).mean(1)), f] for f in range(5)]
    res.append((np.mean(nest), kn, sum(np.array(nest) > cur), [lamsL[np.argmax(np.delete(A, f, 1).mean(1))] for f in range(5)]))
for m_, kn, b5, p in sorted(res, reverse=True)[:8]: print(f"{kn:32s} nested {m_:.5f} (v22 {cur.mean():.5f}) better {b5}/5 picks {p}")
print("--- extended negative grid ---")
lamsL = (-0.4, -0.3, -0.2, -0.15, -0.1, -0.05, 0.0)
for kn in ["hours_since_last_txn:int", "time_of_day_hour", "distance_from_home_km:int"]:
    T = late_te(K[kn]); A = np.array([fm(st + l * T) for l in lamsL]); nest = [A[np.argmax(np.delete(A, f, 1).mean(1)), f] for f in range(5)]
    print(f"{kn:28s} nested {np.mean(nest):.5f} better {sum(np.array(nest) > cur)}/5 picks {[lamsL[np.argmax(np.delete(A, f, 1).mean(1))] for f in range(5)]}")
