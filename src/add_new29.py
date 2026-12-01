"""29 Nov: new OOF sources — sanikamal 4 GBDT, monya1 34-model LM stack (npz), areebbb n30 (xgb/lm/calibrated). Leak test + add to stacks."""
import glob, numpy as np, pandas as pd
src = open("src/add_next2060.py").read(); pre = src.split("new = {}")[0]; exec(pre)
from scipy.stats import rankdata
lgr = lambda v: (lambda r: np.log(r / (1 - r)))((rankdata(v) - 0.5) / len(v))
raw = {}
for p in sorted(glob.glob("ext/sani/oof_*.npy")): raw["sani_" + p.split("oof_")[1][:-4]] = np.load(p)
z = np.load("ext/monyapack/monya1_34m_lm_stack.npz"); assert (z["train_id"] == np.arange(len(y))).all(); raw["monya_stack"] = z["oof_logit"]
a = pd.read_csv("ext/pub792/areeb_n30_oof.csv").sort_values("id")
for cc in ["xgb_oof", "lm_oof", "calibrated_oof"]: raw["areeb_" + cc] = a[cc].values
new, jump = {}, {}
for nm, v in raw.items():
    w = lgr(v); new[nm] = w
    sm = np.bincount(g, weights=w); gm = np.where(c[g] > 1, (sm[g] - w) / np.maximum(c[g] - 1, 1), w)
    l0 = cv(np.column_stack([O["gpt2"].values, w])).mean(); l1 = cv(np.column_stack([O["gpt2"].values, w, gm])).mean(); jump[nm] = (l1 - l0) * 1e5
    print(f"{nm:28s} OOF {roc_auc_score(y, w):.5f} max corr {O.corrwith(pd.Series(w)).max():.4f} leak jump {jump[nm]:+.1f}e-5", flush=True)
ok = [k for k in new if jump[k] < 2.0]; print("non-leaky:", ok, flush=True)
leaky = pd.read_csv("cache/leaky_members.csv").iloc[:, 0].tolist(); clean = [k for k in O.columns if k not in leaky]
Z = np.load("cache/busya_Z_oof.npy")
groups = [("sani", [k for k in new if k.startswith("sani")]), ("monya", ["monya_stack"]), ("areeb", [k for k in new if k.startswith("areeb")]), ("nonleaky", ok)]
for nm, X in [("full", O.values), ("clean", O[clean].values), ("clean+busya", np.column_stack([O[clean].values, Z]))]:
    b0 = cv(X); out = [f"{nm:11s} {b0.mean():.5f}"]
    for tag, keys in groups:
        if not keys: continue
        b1 = cv(np.column_stack([X] + [new[k] for k in keys])); out.append(f"+{tag} {(b1.mean()-b0.mean())*1e5:+.1f}e-5 ({sum(b1>b0)}/5)")
    print(" | ".join(out), flush=True)
