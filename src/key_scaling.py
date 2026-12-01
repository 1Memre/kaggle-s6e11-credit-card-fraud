"""Screen extra smoothing keys by how their gain grows with the neighbour pool (25/50/100% of a fold), on top of v22 (hours 0.1 + balance int 0.1).
Test pools are ~2.1x a fold, so keys whose gain rises with pool size may help on test even if the in-fold gain is small."""
import numpy as np, pandas as pd
src = open("src/lam_scaling.py").read(); exec(src.split("lams = ")[0])
H = raw["hours_since_last_txn"].values[:n]; B = raw["account_balance_usd"].str.split(".").str[0].values[:n]
full = np.ones(n, bool); st = smooth_pool(smooth_pool(s[:n], H, 0.1, full), B, 0.1, full); base = fm(st).mean(); print(f"v22 (CV) {base:.5f}", flush=True)
K = {c: raw[c].values[:n] for c in ["amount_usd", "distance_from_home_km", "velocity_score", "merchant_risk_score", "card_age_months", "customer_age", "time_of_day_hour", "txn_count_last_24h"]}
for c in ["amount_usd", "distance_from_home_km", "velocity_score", "merchant_risk_score"]: K[c + ":int"] = raw[c].str.split(".").str[0].values[:n]
pools = {q: (rng.random(n) < q if q < 1 else full) for q in (0.25, 0.5, 1.0)}
for kn, kv in K.items():
    row = []
    for q, pool in pools.items():
        best = max((fm(smooth_pool(st, kv, l, pool)).mean(), l) for l in (0.0, 0.05, 0.1, 0.15)); row.append((q, best[0] - base, best[1]))
    slope = (row[2][1] - row[0][1]) / np.log(4)
    print(f"{kn:24s} " + "  ".join(f"q{q}: {g*1e5:+5.1f} (lam {l})" for q, g, l in row) + f"   slope/ln(pool) {slope*1e5:+.1f}  -> extrapolated x2.1: {(row[2][1] + slope*np.log(2.1))*1e5:+.1f}", flush=True)
