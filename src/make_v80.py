"""v80b = kalidenaiarys independent fold check 0.95801 + smoothing + zones (v65b recipe)."""
exec(open("src/make_v56.py").read().split("M = load(")[0])
A = load("ext/pub799/kali801.csv"); D = load("ext/pub779/dennis.csv")
print("areeb782 vs dennis779 1-spearman", 1 - spearmanr(A, D).correlation)
print("zone max pct in areeb782", rk(A)[zone].max(), " nz-zone share below", (rk(A)[nz] < rk(A)[zone].max()).mean())
s2 = post(L(A)); pd.DataFrame({"id": ids, "is_fraud": 1 / (1 + np.exp(-s2))}).to_csv("subs/v80b.csv", index=False)
v56 = pd.read_csv("subs/v56b.csv").set_index("id").loc[ids].is_fraud.values
print("v80b vs v56b 1-spearman", 1 - spearmanr(s2, v56).correlation)
