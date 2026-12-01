"""IEEE-CIS-style pseudo-UID: combine customer-profile columns into a 'client id' and smooth the score inside those groups
(same-fold neighbours in CV), on top of v22. Reports group size stats and nested-lambda gains."""
import numpy as np, pandas as pd
src = open("src/nbr_smooth3.py").read(); exec(src.split("st0 = smooth(")[0])
st = smooth(smooth(s[:n], raw["hours_since_last_txn"].values, 0.1), raw["account_balance_usd"].str.split(".").str[0].values, 0.1)
cur = fm(st); print("v22 (CV)", cur.mean().round(5), flush=True)
J = lambda *cs: raw[list(cs)].astype(str).agg("|".join, axis=1).values
U = {"age+cardage": J("customer_age", "card_age_months"), "age+cardage+type": J("customer_age", "card_age_months", "card_type"),
     "age+cardage+type+device": J("customer_age", "card_age_months", "card_type", "device_type"),
     "age+cardage+balanceint": np.array([a + "|" + b for a, b in zip(J("customer_age", "card_age_months"), raw["account_balance_usd"].str.split(".").str[0])]),
     "age+cardage+disputes": J("customer_age", "card_age_months", "prior_disputes"), "age+device+channel": J("customer_age", "device_type", "channel"),
     "cardage+type+device": J("card_age_months", "card_type", "device_type"), "age+cardage+category": J("customer_age", "card_age_months", "merchant_category")}
for kn, kv in U.items():
    sz = pd.Series(kv).value_counts(); m, b5, p = nested(lambda l: smooth(st, kv, l), cur)
    print(f"{kn:28s} groups {len(sz):7d} median size {int(sz.median()):5d}  nested {m:.5f} better {b5}/5 picks {p}", flush=True)
