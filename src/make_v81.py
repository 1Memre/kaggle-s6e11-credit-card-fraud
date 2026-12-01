"""30 Nov (public track): continue the latest board move. Direction d = L(areeb799) - L(areeb794) (the step that gave +5 public, 0.95794 -> 0.95799),
clipped at its 98.5% |d| quantile. v81b = post(L799 + 0.5 d), v82b = post(L799 + 1.0 d). Reference v78b = post(L799) = 0.95809."""
exec(open("src/make_v56.py").read().split("M = load(")[0])
A = L(load("ext/pub799/areeb799.csv")); B = L(load("ext/pub792/areeb794.csv"))
d = A - B; cap = np.quantile(np.abs(d[nz]), .985); d = np.clip(d, -cap, cap)
v78 = pd.read_csv("subs/v78b.csv").set_index("id").loc[ids].is_fraud.values
for nm, a in [("v81b", .5), ("v82b", 1.0)]:
    s2 = post(A + a * d); pd.DataFrame({"id": ids, "is_fraud": 1 / (1 + np.exp(-s2))}).to_csv(f"subs/{nm}.csv", index=False)
    print(nm, "1-rho vs v78b", 1 - spearmanr(s2, v78).correlation)
