"""Quick check on fold 0: TabICL on raw columns vs raw + v3 target encodings (te3, in-fold).
Context: NCTX rows from the fold's training part (all frauds + negatives); queries: NQ rows of the held-out fold."""
import sys, time, numpy as np, pandas as pd, torch
sys.path.insert(0, "src"); from features import load, folds, CAT_STR
from te3 import load_fold
from tabicl import TabICLClassifier
from sklearn.metrics import roc_auc_score
NCTX, NQ, NEST = 8000, 20000, 2
tr, te, y, _ = load(); a, b = folds(y)[0]
X = tr.drop(columns=["id"]).reset_index(drop=True)
for c in CAT_STR: X[c] = X[c].astype("category")
A, B, _ = load_fold(0)
rs = np.random.RandomState(0)
ia_pos = np.where(y[a] == 1)[0]; ia_neg = np.where(y[a] == 0)[0]
npos = min(len(ia_pos), int(0.2 * NCTX))   # frauds at most 20% of the context
ia = np.r_[rs.choice(ia_pos, npos, replace=False), rs.choice(ia_neg, NCTX - npos, replace=False)]
VCOLS = [c for c in A.columns if c.startswith("te_v_")]   # the 24 per-value encodings only (memory)
A, B = A[VCOLS], B[VCOLS]
ib = rs.choice(len(b), NQ, replace=False)
dev = "mps" if torch.backends.mps.is_available() else "cpu"
for name, Xa, Xb in [("raw", X.iloc[a].reset_index(drop=True), X.iloc[b].reset_index(drop=True)),
                     ("raw + TE", pd.concat([X.iloc[a].reset_index(drop=True), A], axis=1), pd.concat([X.iloc[b].reset_index(drop=True), B], axis=1))]:
    t0 = time.time()
    m = TabICLClassifier(device=dev, n_estimators=NEST, batch_size=1, use_amp=True, kv_cache=True, random_state=0)
    m.fit(Xa.iloc[ia], y[a][ia])
    p = np.concatenate([m.predict_proba(Xb.iloc[ib[i:i + 1000]])[:, 1] for i in range(0, len(ib), 1000)])
    print(f"{name:10s}: AUC on {NQ} fold-0 rows {roc_auc_score(y[b][ib], p):.5f} ({time.time() - t0:.0f}s, {Xa.shape[1]} cols)", flush=True)
    del m; torch.mps.empty_cache() if dev == "mps" else None
