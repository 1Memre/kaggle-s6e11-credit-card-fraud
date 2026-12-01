"""'Correct' step of Correct & Smooth: for validation fold f, residual r = y - p_cal (p_cal = cross-fitted isotonic of the v22-style
smoothed OOF score) averaged per exact-value group over the OTHER folds' rows, shrunk by group size: s' = s + beta * mean_r * n/(n+k).
Control: same with groups randomly shuffled (same sizes) -> leak/noise floor. Nested beta."""
import numpy as np, pandas as pd
from sklearn.isotonic import IsotonicRegression
src = open("src/nbr_smooth3.py").read(); exec(src.split("st0 = smooth(")[0])
st = smooth(smooth(s[:n], raw["hours_since_last_txn"].values, 0.1), raw["account_balance_usd"].str.split(".").str[0].values, 0.1)
cur = fm(st); print("v22 (CV)", cur.mean().round(5), flush=True)
p = np.zeros(n)
for a, b in F: p[b] = IsotonicRegression(out_of_bounds="clip", y_min=1e-5, y_max=1 - 1e-5).fit(st[a], y[a]).predict(st[b])
r = y - p
def corr_feat(kv, k=50):
    out = np.zeros(n); kv = pd.Series(kv[:n]).astype(str).values
    for a, b in F:
        d = pd.DataFrame({"k": kv[a], "r": r[a]}).groupby("k")["r"].agg(["mean", "count"])
        m = pd.Series(kv[b]).map(d["mean"]).fillna(0).values; c = pd.Series(kv[b]).map(d["count"]).fillna(0).values
        out[b] = m * c / (c + k)
    return out / p.mean()                   # relative residual
betas = (0.0, 0.1, 0.2, 0.4, 0.8, 1.6)
rng = np.random.default_rng(0)
for kn in ["hours_since_last_txn", "account_balance_usd:int", "time_of_day_hour", "card_age_months", "merchant_risk_score"]:
    kv = raw["account_balance_usd"].str.split(".").str[0].values if kn.endswith(":int") else raw[kn].values
    for tag, key in [("real", kv), ("shuffled", rng.permutation(kv[:n]))]:
        T = corr_feat(key); m, b5, picks = nested(lambda l: st + l * T, cur) if False else (None, None, None)
        A = np.array([fm(st + bt * T) for bt in betas]); nest = [A[np.argmax(np.delete(A, f, 1).mean(1)), f] for f in range(5)]
        print(f"{kn:24s} {tag:8s} nested {np.mean(nest):.5f} (v22 {cur.mean():.5f}) better {sum(np.array(nest) > cur)}/5 picks {[betas[np.argmax(np.delete(A, f, 1).mean(1))] for f in range(5)]}", flush=True)
