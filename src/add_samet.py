"""29 Nov: Samet Coskun 58 own OOF members (same folds). Per-member AUC / max corr / leak jump, then add (all / non-leaky) to full / clean / clean+busya stacks.
Then: best stack variant as mix component check is separate."""
import glob, numpy as np, pandas as pd
src = open("src/add_next2060.py").read(); pre = src.split("new = {}")[0]; exec(pre)
from scipy.stats import rankdata
lgr = lambda v: (lambda r: np.log(r / (1 - r)))((rankdata(v) - 0.5) / len(v))
man = pd.read_csv("ext/samet/manifest.csv")
new, jump = {}, {}
for nm in man.name:
    if nm.startswith("stack_"): continue
    w = lgr(np.load(f"ext/samet/oof_{nm}.npy").astype(float)); new[nm] = w
    sm = np.bincount(g, weights=w); gm = np.where(c[g] > 1, (sm[g] - w) / np.maximum(c[g] - 1, 1), w)
    l0 = cv(np.column_stack([O["gpt2"].values, w])).mean(); l1 = cv(np.column_stack([O["gpt2"].values, w, gm])).mean(); jump[nm] = (l1 - l0) * 1e5
    print(f"{nm:40s} OOF {roc_auc_score(y, w):.5f} max corr {O.corrwith(pd.Series(w)).max():.4f} leak jump {jump[nm]:+.1f}e-5", flush=True)
ok = [k for k in new if jump[k] < 2.0 and "10f" not in k and "pl" not in k.split("_") and "pseudo" not in k]
print("non-leaky (also excluding 10-fold / pseudo-label):", len(ok), flush=True)
pd.Series(ok).to_csv("cache/samet_ok.csv", index=False)
leaky = pd.read_csv("cache/leaky_members.csv").iloc[:, 0].tolist(); clean = [k for k in O.columns if k not in leaky]
Z = np.load("cache/busya_Z_oof.npy")
for nm, X in [("full", O.values), ("clean", O[clean].values), ("clean+busya", np.column_stack([O[clean].values, Z]))]:
    b0 = cv(X); out = [f"{nm:11s} {b0.mean():.5f}"]
    for tag, keys in [("all58", list(new)), ("ok", ok)]:
        b1 = cv(np.column_stack([X] + [new[k] for k in keys])); out.append(f"+{tag} {(b1.mean()-b0.mean())*1e5:+.1f}e-5 ({sum(b1>b0)}/5) {np.round((b1-b0)*1e5,1)}")
    print(" | ".join(out), flush=True)
