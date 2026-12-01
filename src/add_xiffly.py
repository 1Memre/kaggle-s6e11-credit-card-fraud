"""xiffly bank (11 members; DIFFERENT fold partitions: 20-fold XGB token members, 5-fold CatBoost/BPE with other seeds).
Per-member AUC/corr/leak test, then add to full / clean / clean+busya stack (C=0.03). Gains are optimistic because the
members' OOF for our training rows came from models that saw our held-out fold."""
import sys, glob, numpy as np, pandas as pd
src = open("src/add_next2060.py").read(); pre = src.split("new = {}")[0]; exec(pre)
new = {}
for p in sorted(glob.glob("ext/xiffly/models/*/predictions.npz")):
    nm = p.split("/")[3]; w = np.load(p)["oof_margin"]; new[nm] = w
    sm = np.bincount(g, weights=w); gm = np.where(c[g] > 1, (sm[g] - w) / np.maximum(c[g] - 1, 1), w)
    l0 = cv(np.column_stack([O["gpt2"].values, w])).mean(); l1 = cv(np.column_stack([O["gpt2"].values, w, gm])).mean()
    print(f"{nm:26s} OOF {roc_auc_score(y, w):.5f} max corr {O.corrwith(pd.Series(w)).max():.4f} leak jump {(l1-l0)*1e5:+.1f}e-5", flush=True)
leaky = pd.read_csv("cache/leaky_members.csv").iloc[:, 0].tolist(); clean = [k for k in O.columns if k not in leaky]
W = np.column_stack(list(new.values())); Z = np.load("cache/busya_Z_oof.npy")
best = [k for k in new if k.startswith("05_") or k.startswith("11_") or k.startswith("08_")]; Wb = np.column_stack([new[k] for k in best])
for nm, X in [("full", O.values), ("clean", O[clean].values), ("clean+busya", np.column_stack([O[clean].values, Z]))]:
    b0 = cv(X); b1 = cv(np.column_stack([X, W])); b2 = cv(np.column_stack([X, Wb]))
    print(f"{nm:11s} {b0.mean():.5f} -> +11 {b1.mean():.5f} ({(b1.mean()-b0.mean())*1e5:+.1f}e-5, {sum(b1>b0)}/5) | +3 distinct {b2.mean():.5f} ({(b2.mean()-b0.mean())*1e5:+.1f}e-5, {sum(b2>b0)}/5)", flush=True)
