import sys, glob, json, numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score
sys.path.insert(0, "src"); from features import folds
tr_id = pd.read_csv("data/train.csv", usecols=["id"]).id.values; te_id = pd.read_csv("data/test.csv", usecols=["id"]).id.values
y = pd.read_csv("data/train.csv", usecols=["is_fraud"]).is_fraud.astype(int).values
ours = np.zeros(len(y), int)
for k, (_, b) in enumerate(folds(y)): ours[b] = k
def rep(name, o):
    pf = [roc_auc_score(y[ours == k], o[ours == k]) for k in range(5)]
    print(f"  {name:40s} pooled {roc_auc_score(y, o):.5f} fold-mean {np.mean(pf):.5f}")
print("MathsOnChain folds identical:", (np.load("ext/moc/fold_ids.npy") == ours).mean())
for f in sorted(glob.glob("ext/moc/oof_*.npy")): rep("moc/" + f.split("oof_")[1][:-4], np.load(f))
man = json.loads(open("ext/alex/oof_manifest.json").read())
print("alex manifest entries:", len(man), "| files:", len(glob.glob("ext/alex/oof_*.npy")))
for k, m in man.items():
    o = np.load(f"ext/alex/oof_{k}.npy"); t = np.load(f"ext/alex/test_{k}.npy")
    assert len(o) == len(y) and len(t) == len(te_id)
    rep("alex/" + m["name"][:34], o)
for f in sorted(glob.glob("ext/sadam/pair_oof_*.csv")):
    d = pd.read_csv(f); t = pd.read_csv(f.replace("pair_oof_", "pair_test_"))
    ok = (d.id.values == tr_id).all() and (t.id.values == te_id).all()
    rep("sadam/" + f.split("pair_oof_")[1][:-4] + ("" if ok else " ID-ORDER-MISMATCH"), d.is_fraud.values)
