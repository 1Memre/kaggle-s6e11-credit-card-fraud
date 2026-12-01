"""Greedy forward selection of honest neighbour-smoothing keys (raw columns + number parts), nested lambda per step."""
import numpy as np, pandas as pd
src = open("src/nbr_smooth3.py").read()
exec(src.split("st0 = smooth(")[0])
FL = ["amount_usd", "hours_since_last_txn", "distance_from_home_km", "account_balance_usd", "velocity_score", "merchant_risk_score"]
K = {c: raw[c].values for c in raw.columns if c not in ("id", "is_fraud")}
for c in FL:
    v = raw[c]; ip = v.str.split(".").str[0]; dp = v.str.split(".").str[1].fillna("")
    K[f"{c}:int"] = ip.values; K[f"{c}:dec"] = dp.values
st = s[:n].copy(); cur = base.copy(); chosen = []
for step in range(6):
    best = None
    for kn, kv in K.items():
        if kn in [c for c, _ in chosen]: continue
        m, b5, p = nested(lambda l: smooth(st, kv, l), cur)
        if best is None or m > best[0]: best = (m, kn, b5, p)
    if best[0] <= cur.mean() + 2e-6: print("stop: best", best); break
    lam = max(set(best[3]), key=best[3].count); st = smooth(st, K[best[1]], lam); cur = fm(st); chosen.append((best[1], lam))
    print(f"step {step+1}: + {best[1]} (lam {lam}) -> {cur.mean():.5f}  vs v18a better {sum(cur > base)}/5  picks {best[3]}", flush=True)
print("chosen", chosen)
