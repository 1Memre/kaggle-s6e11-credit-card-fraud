"""TabICL speed/quality check: 20k-row context (all-fraud-enriched sample), predict 20k held-out rows."""
import sys, time, numpy as np, pandas as pd, torch
sys.path.insert(0, "src"); from features import load, CAT_STR
from tabicl import TabICLClassifier
from sklearn.metrics import roc_auc_score
tr, te, y, _ = load()
X = tr.drop(columns=["id"]).copy()
for c in CAT_STR: X[c] = X[c].astype("category")
rs = np.random.RandomState(0)
pos = np.where(y == 1)[0]; neg = np.where(y == 0)[0]
ctx = np.r_[rs.choice(pos, 2000, replace=False), rs.choice(neg, 18000, replace=False)]
rest = np.setdiff1d(np.arange(len(y)), ctx); q = rs.choice(rest, 20000, replace=False)
dev = "mps" if torch.backends.mps.is_available() else "cpu"
print("device", dev, flush=True)
CH = int(sys.argv[1]) if len(sys.argv) > 1 else 2000
t0 = time.time(); m = TabICLClassifier(device=dev, n_estimators=4, batch_size=1, use_amp=True, kv_cache=True); m.fit(X.iloc[ctx], y[ctx]); print("fit", round(time.time() - t0, 1), "s", flush=True)
t0 = time.time(); p = np.concatenate([m.predict_proba(X.iloc[q[i:i + CH]])[:, 1] for i in range(0, len(q), CH)]); dt = time.time() - t0
print(f"predict 20k rows: {dt:.1f}s -> {20000 / dt:.0f} rows/s | AUC on 20k {roc_auc_score(y[q], p):.4f}")
