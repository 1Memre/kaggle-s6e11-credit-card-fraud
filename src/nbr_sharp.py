"""Sharpening (negative lambda) within exact-value groups, on top of v22; nested lambda over [-0.3 .. 0.3]."""
import numpy as np, pandas as pd
src = open("src/nbr_smooth3.py").read(); exec(src.split("st0 = smooth(")[0])
st = smooth(smooth(s[:n], raw["hours_since_last_txn"].values, 0.1), raw["account_balance_usd"].str.split(".").str[0].values, 0.1)
cur = fm(st); print("v22 (CV)", cur.mean().round(5), flush=True)
lams = (-0.3, -0.2, -0.1, -0.05, 0.0, 0.05, 0.1)
K = {c: raw[c].values for c in raw.columns if c not in ("id", "is_fraud")}
for c in ["amount_usd", "distance_from_home_km", "velocity_score", "merchant_risk_score"]: K[f"{c}:int"] = raw[c].str.split(".").str[0].values
res = []
for kn, kv in K.items():
    m, b5, p = nested(lambda l: smooth(st, kv, l), cur); res.append((m, kn, b5, p))
for m, kn, b5, p in sorted(res, reverse=True)[:8]: print(f"{kn:30s} nested {m:.5f} better {b5}/5 picks {p}")
