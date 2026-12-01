"""30 Nov: 'best file per sector' — for each segment (merchant_category / channel / card_type / n_flags / device), pick among
v68a/v74a/v75a/v76a OOF (full recipe) the one with best AUC on the other 4 folds, apply on the held-out fold. Compare with v76a."""
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score
exec(open("src/cmp_73_74.py").read().split("S = lgr(")[0])
SA = lgr(np.load("oof/stack_combo_all_oof.npy")); SN = lgr(np.load("oof/stack_combo_nndv_oof.npy"))
FILES = {"v68a": zf(rec(.7 * lgr(.125 * C["st"] + .125 * C["sam2"] + .25 * C["g12"] + .5 * C["gcv"]) + .3 * C["wall"])),
         "v74a": zf(rec(.8 * lgr(.375 * SN + .125 * C["sam2"] + .5 * C["gcv"]) + .2 * C["wall"])),
         "v75a": zf(rec(.9 * lgr(.5 * SA + .5 * C["gcv"]) + .1 * C["wall"])),
         "v76a": zf(rec(.85 * lgr(.4 * SA + .1 * C["sam2"] + .5 * C["gcv"]) + .15 * C["wall"]))}
K = list(FILES); ref = fm(FILES["v76a"]); print("v76a", ref.mean().round(6), flush=True)
tr = pd.read_csv("data/train.csv")
nfl = (tr[B6].astype(int).sum(axis=1) + (tr.cvv_retry_count > 0) + (tr.prior_disputes > 0)).clip(0, 3).astype(str).values
SEG = {"merchant_category": tr.merchant_category.astype(str).values, "channel": tr.channel.astype(str).values, "card_type": tr.card_type.astype(str).values,
       "device_type": tr.device_type.astype(str).values, "n_flags": nfl}
fold = np.zeros(n, int)
for k_, (_, b) in enumerate(F): fold[b] = k_
for nm, seg in SEG.items():
    out = []
    for f in range(5):
        s = FILES["v76a"].copy(); tr_m = fold != f; picks = {}
        for g in np.unique(seg):
            m = (seg == g) & tr_m
            if y[m].sum() < 20: continue
            best = max(K, key=lambda k: roc_auc_score(y[m], FILES[k][m])); picks[g] = best
            mm = (seg == g) & ~tr_m; s[mm] = FILES[best][mm]
        b_ = F[f][1]; out.append(roc_auc_score(y[b_], s[b_]) - ref[f])
    out = np.array(out) * 1e5; print(f"{nm:18s} nested {out.mean():+.2f} ({(out>0).sum()}/5) {np.round(out,1)}", flush=True)
