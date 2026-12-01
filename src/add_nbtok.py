"""29 Nov: token-NB members (plain / weighted): leak jump, corr, add to full/clean stacks, and as small mix component on v68 recipe."""
import numpy as np, pandas as pd
src = open("src/add_next2060.py").read(); pre = src.split("new = {}")[0]; exec(pre)
from scipy.stats import rankdata
lgr = lambda v: (lambda r: np.log(r / (1 - r)))((rankdata(v) - 0.5) / len(v))
new = {"nb": lgr(np.load("oof/nbtok_oof.npy")), "nbw": lgr(np.load("oof/nbtokw_oof.npy"))}
for nm, w in new.items():
    sm = np.bincount(g, weights=w); gm = np.where(c[g] > 1, (sm[g] - w) / np.maximum(c[g] - 1, 1), w)
    l0 = cv(np.column_stack([O["gpt2"].values, w])).mean(); l1 = cv(np.column_stack([O["gpt2"].values, w, gm])).mean()
    print(f"{nm}: OOF {roc_auc_score(y, w):.5f} max corr {O.corrwith(pd.Series(w)).max():.4f} leak jump {(l1-l0)*1e5:+.1f}e-5", flush=True)
leaky = pd.read_csv("cache/leaky_members.csv").iloc[:, 0].tolist(); clean = [k for k in O.columns if k not in leaky]
for nm, X in [("full", O.values), ("clean", O[clean].values)]:
    b0 = cv(X); out = [f"{nm:6s} {b0.mean():.5f}"]
    for tag, keys in [("nbw", ["nbw"]), ("both", ["nb", "nbw"])]:
        b1 = cv(np.column_stack([X] + [new[k] for k in keys])); out.append(f"+{tag} {(b1.mean()-b0.mean())*1e5:+.1f}e-5 ({sum(b1>b0)}/5)")
    print(" | ".join(out), flush=True)
