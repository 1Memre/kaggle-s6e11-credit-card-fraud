"""v22a = v18a + honest neighbour smoothing: exact hours_since_last_txn (lam 0.1), then integer part of account_balance_usd (lam 0.1).
v22b = v22a + card_age_months 0.3, time_of_day_hour 0.3, distance_from_home_km 0.05, channel 0.3 (greedy; key selection not nested).
Test: groups among test rows only."""
import numpy as np, pandas as pd
from scipy.stats import rankdata, spearmanr
lg = lambda r: np.log(r / (1 - r)); L = lambda v: lg((rankdata(v) - 0.5) / len(v))
v18 = pd.read_csv("subs/v18a.csv"); te = pd.read_csv("data/test.csv", dtype=str); assert (v18.id.astype(str).values == te.id.values).all()
def sm(s, key, lam, k=1):
    g = pd.factorize(key)[0]; cnt = np.bincount(g); sw = np.bincount(g, weights=s)
    me = np.where(cnt[g] > 1, (sw[g] - s) / np.maximum(cnt[g] - 1, 1), s); return s + lam * (cnt[g] - 1) / (cnt[g] - 1 + k) * (me - s)
s = L(v18.is_fraud.values)
a = sm(sm(s, te["hours_since_last_txn"], 0.1), te["account_balance_usd"].str.split(".").str[0], 0.1)
b = a
for c, l in [("card_age_months", 0.3), ("time_of_day_hour", 0.3), ("distance_from_home_km", 0.05), ("channel", 0.3)]: b = sm(b, te[c], l)
for nm, v in [("v22a", a), ("v22b", b)]:
    pd.DataFrame({"id": v18.id, "is_fraud": 1 / (1 + np.exp(-v))}).to_csv(f"subs/{nm}.csv", index=False)
    print(nm, "rank corr vs v18a", round(spearmanr(s, v).correlation, 6), "| vs v21a", round(spearmanr(L(pd.read_csv('subs/v21a.csv').is_fraud.values), v).correlation, 6))
