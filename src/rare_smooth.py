"""Out-of-box: which groups carry the copy signal? Rare exact values (group of 2-5) are more likely copies of ONE original row than
common values (hours=1.0 in hundreds of rows). Test smoothing weight schemes on the CLEAN stack (honest CV; leaky members dropped)."""
import numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
src = open("src/lam_scaling.py").read(); exec(src.split("lams = ")[0])
import os
if os.path.exists("cache/s_clean_oof.npy"): s_cl = np.load("cache/s_clean_oof.npy")
else:
    O = pd.read_parquet("cache/stack_O.parquet").astype(np.float64); leaky = pd.read_csv("cache/leaky_members.csv").iloc[:, 0].tolist()
    Xc = O[[c for c in O.columns if c not in leaky]].values; s_cl = np.zeros(n)
    for a, b in F:
        mu, sd = Xc[a].mean(0), Xc[a].std(0) + 1e-9
        s_cl[b] = LogisticRegression(C=0.03, max_iter=5000, tol=1e-8).fit((Xc[a] - mu) / sd, y[a]).decision_function((Xc[b] - mu) / sd)
    np.save("cache/s_clean_oof.npy", s_cl)
base = fm(s_cl); print(f"clean {base.mean():.5f}", flush=True)
Ntot = {k: pd.Series(v).map(pd.Series(v).value_counts()).values for k, v in [("h", H), ("b", B)]}   # global train frequency of the value
def sm(st, kv, lam, wfun):
    g = pd.factorize(pd.Series(kv).astype(str) + "#" + pd.Series(fold).astype(str))[0]; c = np.bincount(g); su = np.bincount(g, weights=st)
    ce = c[g] - 1; me = np.where(ce > 0, (su[g] - st) / np.maximum(ce, 1), st); return st + lam * wfun(ce) * (me - st)
schemes = {"cur (n/(n+1))": lambda ce: ce / (ce + 1), "const": lambda ce: (ce > 0) * 1.0, "1/sqrt": lambda ce: (ce > 0) / np.sqrt(np.maximum(ce, 1)),
           "only<=2": lambda ce: ((ce > 0) & (ce <= 2)) * 1.0, "only<=5": lambda ce: ((ce > 0) & (ce <= 5)) * 1.0, "only>5": lambda ce: (ce > 5) * 1.0,
           "only>20": lambda ce: (ce > 20) * 1.0}
for kn, kv in [("hours", H), ("bal_int", B), ("balance_exact", raw["account_balance_usd"].values[:n]), ("amount_exact", raw["amount_usd"].values[:n]),
               ("distance_exact", raw["distance_from_home_km"].values[:n])]:
    g = pd.factorize(pd.Series(kv).astype(str) + "#" + pd.Series(fold).astype(str))[0]; ce = np.bincount(g)[g] - 1
    print(f"{kn}: rows with neighbours {np.mean(ce > 0):.3f}, median group {np.median(ce[ce > 0]) + 1 if (ce > 0).any() else 0}", flush=True)
    for sn, wf in schemes.items():
        r = []
        for lam in (0.05, 0.1, 0.2, 0.4):
            f = fm(sm(s_cl, kv, lam, wf)); r.append((f.mean() - base.mean(), lam, int(sum(f > base))))
        b_ = max(r); print(f"   {sn:14s} best {b_[0]*1e5:+5.1f}e-5 lam {b_[1]} ({b_[2]}/5)", flush=True)
