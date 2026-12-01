"""Scan the banks downloaded 15 Nov (ext/golem, ext/subodh, ext/sk, ext/alexc, ext/g2026v2): pair oof/test files, check length,
AUC, per-fold AUC, max rank-corr to the current stack members; write ext/newbank/bank.npz with the usable ones.
Golem a/h/i are skipped (early-stopped on the scored fold, disclosed by the author). Usage: python src/new_banks.py"""
import sys, os, glob, json, numpy as np, pandas as pd
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score
sys.path.insert(0, "src"); from features import folds
y = pd.read_csv("data/train.csv", usecols=["is_fraud"]).is_fraud.astype(int).values; F = folds(y); n, nt = len(y), 299984
pairs = {}
for m in "bcdefg": pairs[f"gl_{m}"] = (f"ext/golem/oof_{m}.npy", f"ext/golem/test_{m}.npy")
for f in glob.glob("ext/subodh/*_oof.npy"):
    k = os.path.basename(f)[:-8]; t = f"ext/subodh/{k}_preds.npy"
    if os.path.exists(t): pairs[f"sb_{k}"] = (f, t)
for f in glob.glob("ext/sk/oof_*.npy"):
    k = os.path.basename(f)[4:-4]; t = f"ext/sk/pred_{k}.npy"
    if os.path.exists(t): pairs[f"sk_{k}"] = (f, t)
old = json.load(open("ext/alex/oof_manifest.json"))
for k in json.load(open("ext/alexc/oof_manifest.json")):
    a, b = np.load(f"ext/alexc/oof_{k}.npy"), np.load(f"ext/alex/oof_{k}.npy") if k in old else None
    if b is None or np.abs(rankdata(a) - rankdata(b)).max() > 0: pairs[f"ac_{k}"] = (f"ext/alexc/oof_{k}.npy", f"ext/alexc/test_{k}.npy")
print("alexc members that differ from the old alex bank:", [k for k in pairs if k.startswith("ac_")])
ref = pd.read_parquet("cache/stack_O.parquet") if os.path.exists("cache/stack_O.parquet") else None
R = None if ref is None else np.column_stack([rankdata(ref[c]) for c in ref.columns])
keep, rows = {}, []
for k, (fo, ft) in sorted(pairs.items()):
    o, t = np.load(fo).astype(np.float64).ravel(), np.load(ft).astype(np.float64).ravel()
    if len(o) != n or len(t) != nt or not np.isfinite(o).all() or not np.isfinite(t).all(): rows.append((k, "bad shape/nan", len(o), len(t))); continue
    auc = roc_auc_score(y, o); fa = [roc_auc_score(y[b], o[b]) for _, b in F]
    mc = np.nan if R is None else max(abs(np.corrcoef(rankdata(o), R[:, j])[0, 1]) for j in range(R.shape[1]))
    rows.append((k, round(auc, 5), round(np.std(fa), 5), round(mc, 5))); 
    if auc > 0.90 and (np.isnan(mc) or mc < 0.9995): keep[k] = (o, t)
for r in rows: print(r)
os.makedirs("ext/newbank", exist_ok=True)
np.savez("ext/newbank/bank.npz", names=np.array(list(keep)), oof=np.column_stack([v[0] for v in keep.values()]), test=np.column_stack([v[1] for v in keep.values()]))
print(len(keep), "members kept ->", "ext/newbank/bank.npz")
