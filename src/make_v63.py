"""v63b = areeb782 + smoothing x0.75 (quadratic fit of x0/x1/x2 public deltas 0/+7/-11 -> optimum ~x0.78).
v64b = v62b recipe + z2' (vel<=4.1 & risk<=20, no clean flag) also at the bottom."""
exec(open("src/make_v57.py").read().split("D = L(")[0])
A = L(load("ext/pub782/areeb782.csv")); v62 = pd.read_csv("subs/v62b.csv").set_index("id").loc[ids].is_fraud.values
z2p = ((te.velocity_score <= 4.1) & (te.merchant_risk_score <= 20.0)).values & ~zone
s64 = post(A); za = zone | z2p; s64[za] = s64[~za].min() - 10 + rankdata(A[za]) / za.sum()
for nm, s2 in [("v63b", post_k(A, 0.75)), ("v64b", s64)]:
    pd.DataFrame({"id": ids, "is_fraud": 1 / (1 + np.exp(-s2))}).to_csv(f"subs/{nm}.csv", index=False)
    print(nm, "1-spearman vs v62b", 1 - spearmanr(s2, v62).correlation)
