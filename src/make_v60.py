"""v60b = v56b recipe with z2' (velocity<=4.1 & merchant_risk<=20, no clean-flag condition; 919 extra test rows) also sent to the bottom.
v61b = v56b recipe with half smoothing strength (x0.5). Reference: v56b (x1) 0.95786, v57b (x2) 0.95768."""
exec(open("src/make_v57.py").read().split("D = L(")[0])
D = L(load("ext/pub779/dennis.csv")); v56 = pd.read_csv("subs/v56b.csv").set_index("id").loc[ids].is_fraud.values
z2p = ((te.velocity_score <= 4.1) & (te.merchant_risk_score <= 20.0)).values & ~zone
s60 = post(D); za = zone | z2p; s60[za] = s60[~za].min() - 10 + rankdata(D[za]) / za.sum()
s61 = post_k(D, 0.5)
for nm, s2 in [("v60b", s60), ("v61b", s61)]:
    pd.DataFrame({"id": ids, "is_fraud": 1 / (1 + np.exp(-s2))}).to_csv(f"subs/{nm}.csv", index=False)
    print(nm, "1-spearman vs v56b", round(1 - spearmanr(s2, v56).correlation, 7))
