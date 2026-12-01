"""Recalibrate the final v22 score with label-free value frequencies: LR on [s, logcnt_c, s*logcnt_c] (cnt over train+test of the
exact value of column c), fitted on 4 folds' OOF and scored on the 5th (honest, labels of other folds only)."""
import numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
src = open("src/nbr_smooth3.py").read(); exec(src.split("st0 = smooth(")[0])
st = smooth(smooth(s[:n], raw["hours_since_last_txn"].values, 0.1), raw["account_balance_usd"].str.split(".").str[0].values, 0.1)
cur = fm(st); print("v22 (CV)", cur.mean().round(5), flush=True)
FL = ["amount_usd", "hours_since_last_txn", "distance_from_home_km", "account_balance_usd", "velocity_score", "merchant_risk_score"]
lc = {c: np.log(raw[c].map(raw[c].value_counts()).values[:n]) for c in FL}
lc["balance_int"] = np.log(raw["account_balance_usd"].str.split(".").str[0].pipe(lambda v: v.map(v.value_counts())).values[:n])
def cv_lr(cols, C=1.0):
    X = np.column_stack([st] + [lc[c] for c in cols] + [st * lc[c] for c in cols]); p = np.zeros(n)
    for a, b in F:
        mu, sd = X[a].mean(0), X[a].std(0) + 1e-9
        p[b] = LogisticRegression(C=C, max_iter=3000).fit((X[a] - mu) / sd, y[a]).decision_function((X[b] - mu) / sd)
    return fm(p)
print("LR on s alone:", cv_lr([]).mean().round(5))
for c in list(lc):
    f = cv_lr([c]); print(f"+ {c:22s} {f.mean():.5f} better-than-v22 {sum(f > cur)}/5", flush=True)
f = cv_lr(list(lc)); print(f"+ all                    {f.mean():.5f} better-than-v22 {sum(f > cur)}/5")
