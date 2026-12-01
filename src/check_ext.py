import sys, glob, json, numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score
sys.path.insert(0, "src"); from features import folds
y = pd.read_csv("data/train.csv", usecols=["is_fraud"]).is_fraud.astype(int).values
ours = np.zeros(len(y), int)
for k, (_, b) in enumerate(folds(y)): ours[b] = k
fb = pd.read_csv("ext/bank/folds.csv"); print("bank folds.csv cols:", list(fb.columns), fb.shape)
fcol = [c for c in fb.columns if "fold" in c.lower()][0]
tid = pd.read_csv("data/train.csv", usecols=["id"]).id.values
fb = fb.set_index([c for c in fb.columns if c != fcol][0]).loc[tid, fcol].values if fb.shape[1] > 1 else fb[fcol].values
print("bank folds identical to ours:", (fb == ours).mean())
g = np.load("ext/gpt2/fold_ids.npy"); print("gpt2 folds identical:", (g == ours).mean())
man = pd.read_csv("ext/bank/manifest.csv"); print("manifest cols:", list(man.columns)); print("core members:", int(man.core.sum()), "of", len(man))
bad = []
for f in sorted(glob.glob("ext/bank/oof_*.npy")) + ["ext/gpt2/oof.npy"] + sorted(glob.glob("ext/megayak/oof_*.npy")):
    o = np.load(f); n = f.split("/")[-1]
    if len(o) != len(y): bad.append((f, len(o))); continue
    pf = [roc_auc_score(y[ours == k], o[ours == k]) for k in range(5)]
    if f.startswith("ext/megayak") or f.startswith("ext/gpt2") or n.replace("oof_", "").replace(".npy", "") in set(man.name[man.core]):
        print(f"  {f:45s} pooled {roc_auc_score(y, o):.5f} fold-mean {np.mean(pf):.5f}")
print("length mismatches:", bad)
print("test lens:", {f: len(np.load(f)) for f in ["ext/gpt2/test.npy", "ext/megayak/refit_glm_boost.npy"]})
