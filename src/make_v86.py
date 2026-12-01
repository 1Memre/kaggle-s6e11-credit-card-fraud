"""v86b = 0.9 logit-rank(v78b) + 0.1 logit-rank(v84a); zone rows kept parked at the bottom in v78b order. Public test of adding CV stack to the board file."""
exec(open("src/make_v56.py").read().split("M = load(")[0])
B = load("subs/v78b.csv"); A = load("subs/v84a.csv")
s = 0.9 * L(B) + 0.1 * L(A)
s[zone] = s[nz].min() - 10 + rankdata(B[zone]) / zone.sum()
pd.DataFrame({"id": ids, "is_fraud": 1 / (1 + np.exp(-s))}).to_csv("subs/v86b.csv", index=False)
print("v86b vs v78b 1-rho", 1 - spearmanr(s, B).correlation, " vs v84a", 1 - spearmanr(s, A).correlation)
print("zone rows", zone.sum(), "all at bottom:", rk(s)[zone].max() <= zone.sum() / len(s) + 1e-12)
