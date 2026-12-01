"""27 Nov: sylvie23 V17 (GLM + GLM-offset shallow LGBM, same folds SKF5/42) and sameershaikh27 wide pooled stack v25
nested OOF. Per-member AUC/corr/leak test, then add to full / clean / clean+busya stack (C=0.03)."""
import numpy as np, pandas as pd
src = open("src/add_next2060.py").read(); pre = src.split("new = {}")[0]; exec(pre)
from scipy.stats import rankdata
lgr = lambda v: (lambda r: np.log(r / (1 - r)))((rankdata(v) - 0.5) / len(v))
sy = pd.read_csv("ext/sylvie/oof.csv").sort_values("id"); sa = pd.read_csv("ext/sameer3/oof.csv").sort_values("id")
assert (sy.is_fraud.values == y).all() and (sa.is_fraud.values == y).all(), "label/order mismatch"
new = {"sy_glm": lgr(sy.prediction_glm.values), "sy_offset": lgr(sy.prediction_offset.values), "sa_stack": lgr(sa.nested_winner.values)}
for nm, w in new.items():
    sm = np.bincount(g, weights=w); gm = np.where(c[g] > 1, (sm[g] - w) / np.maximum(c[g] - 1, 1), w)
    l0 = cv(np.column_stack([O["gpt2"].values, w])).mean(); l1 = cv(np.column_stack([O["gpt2"].values, w, gm])).mean()
    print(f"{nm:10s} OOF {roc_auc_score(y, w):.5f} max corr {O.corrwith(pd.Series(w)).max():.4f} leak jump {(l1-l0)*1e5:+.1f}e-5", flush=True)
leaky = pd.read_csv("cache/leaky_members.csv").iloc[:, 0].tolist(); clean = [k for k in O.columns if k not in leaky]
Z = np.load("cache/busya_Z_oof.npy")
for nm, X in [("full", O.values), ("clean", O[clean].values), ("clean+busya", np.column_stack([O[clean].values, Z]))]:
    b0 = cv(X); out = [f"{nm:11s} {b0.mean():.5f}"]
    for tag, keys in [("sylvie", ["sy_glm", "sy_offset"]), ("sameer", ["sa_stack"]), ("both", list(new))]:
        b1 = cv(np.column_stack([X] + [new[k] for k in keys])); out.append(f"+{tag} {(b1.mean()-b0.mean())*1e5:+.1f}e-5 ({sum(b1>b0)}/5)")
    print(" | ".join(out), flush=True)
