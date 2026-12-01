import pandas as pd
pd.set_option("display.width", 200); pd.set_option("display.max_columns", 50)
tr = pd.read_csv("data/train.csv"); te = pd.read_csv("data/test.csv")
print(tr.shape, te.shape)
print("fraud rate:", tr.is_fraud.mean().round(4), tr.is_fraud.value_counts().to_dict())
print("missing train:", tr.isna().sum().sum(), "test:", te.isna().sum().sum())
print(tr.dtypes.value_counts())
num = [c for c in tr.columns if tr[c].dtype != object and c not in ("id","is_fraud")]
print(tr[num].describe().T[["mean","std","min","max"]])
print("\nunique counts:"); print(tr.nunique().sort_values())
print("\nfraud rate by single feature (top signals):")
rows=[]
for c in tr.columns:
    if c in ("id","is_fraud"): continue
    if tr[c].nunique() <= 30:
        g = tr.groupby(c).is_fraud.agg(["mean","size"])
        rows.append((c, g["mean"].max()/max(g["mean"].min(),1e-6), g.round(4).to_dict("index")))
for c, ratio, d in sorted(rows, key=lambda r:-r[1])[:12]:
    print(f"{c}: {d}")
from sklearn.metrics import roc_auc_score
print("\nsingle-feature AUC (numeric):")
for c in num:
    a = roc_auc_score(tr.is_fraud, tr[c]); print(f"  {c:28s} {max(a,1-a):.4f}")
