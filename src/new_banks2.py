"""Banks downloaded 15 Nov night (ext/sov, ext/wg, ext/tp, ext/cfa; ext/msv10 is a stack -> mix candidate only).
Builds ext/newbank2/bank.npz with members that have full OOF + test and pass length/AUC checks; prints AUC and max corr to current stack members."""
import sys, os, glob, numpy as np, pandas as pd
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score
sys.path.insert(0, "src"); from features import folds
y = pd.read_csv("data/train.csv", usecols=["is_fraud"]).is_fraud.astype(int).values; F = folds(y); n, nt = len(y), 299984
M = {}
for k in ["newton_cholesky_12stream", "trigen_native_logodds_hybrid", "s24_chimera_bpe_synergy"]:
    M[f"sov_{k}"] = (np.load(f"ext/sov/oof_{k}.npy").ravel(), np.load(f"ext/sov/test_{k}.npy").ravel())
for f in sorted(glob.glob("ext/wg/*.npz")):
    k = os.path.basename(f)[:-4]
    if k == "oof_stack_reference": continue
    z = np.load(f); assert (z["train_id"] == np.arange(n)).all(); M[f"wg_{k}"] = (z["oof"] if "oof" in z.files else z["seed_oof"].mean(1), z["fold_test"].mean(0))
z = np.load("ext/tp/predictions.npz"); assert (z["train_id"] == np.arange(n)).all(); M["tp_tabpack"] = (z["oof"], z["test"])
for name in sorted({os.path.basename(f).split("_fold")[0] for f in glob.glob("ext/cfa/fold_predictions/*.npz")}):
    o = np.full(n, np.nan); t = []
    for k in range(5):
        z = np.load(f"ext/cfa/fold_predictions/{name}_fold{k}.npz"); o[z["valid_index"]] = z["valid"]; t.append(z["test"])
    if np.isnan(o).any(): print("incomplete", name); continue
    # fold check: the valid_index of fold k must equal our fold k
    ok = all(np.array_equal(np.sort(np.load(f"ext/cfa/fold_predictions/{name}_fold{k}.npz")["valid_index"]), np.sort(F[k][1])) for k in range(5))
    print("cfa", name, "same folds:", ok); M[f"cfa_{name}"] = (o, np.mean(t, 0))
ref = pd.read_parquet("cache/stack_O.parquet"); R = np.column_stack([rankdata(ref[c]) for c in ref.columns])
keep = {}
for k, (o, t) in M.items():
    o, t = o.astype(np.float64), t.astype(np.float64)
    if len(o) != n or len(t) != nt or not (np.isfinite(o).all() and np.isfinite(t).all()): print(k, "bad"); continue
    mc = max(abs(np.corrcoef(rankdata(o), R[:, j])[0, 1]) for j in range(R.shape[1]))
    print(f"{k:42s} AUC {roc_auc_score(y, o):.5f}  maxcorr {mc:.5f}")
    if mc < 0.9995: keep[k] = (o, t)
os.makedirs("ext/newbank2", exist_ok=True)
np.savez("ext/newbank2/bank.npz", names=np.array(list(keep)), oof=np.column_stack([v[0] for v in keep.values()]), test=np.column_stack([v[1] for v in keep.values()]))
print(len(keep), "kept")
for nm, (o, t) in {"sov_dediluted": (np.load("ext/sov/oof_sovereign_dediluted_0952572.npy").ravel(), None), "msv10": (np.load("ext/msv10/oof.npy"), None),
                   "wg_stack": (np.load("ext/wg/oof_stack_reference.npz")["stack_oof"], None)}.items():
    print(f"stack candidate {nm:14s} AUC {roc_auc_score(y, o):.5f} per-fold {[round(roc_auc_score(y[b], o[b]), 5) for _, b in F]}")
