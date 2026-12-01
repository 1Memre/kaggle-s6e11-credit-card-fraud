"""Row-level 'fingerprint' match of every competition row against the ORIGINAL 20k rows.
For each row: how many of the high-cardinality columns match a single original row exactly, and that row's label.
Features (label-free w.r.t. competition data, so no leakage): fp_max (best match count), fp_nbest (#orig rows at best),
fp_rate_best (fraud rate of best-matching orig rows), fp_rate_ge{k} / fp_n_ge{k} for k=2,3,4. Cache: cache/fingerprint.parquet"""
import sys, time, numpy as np, pandas as pd
from scipy import sparse
sys.path.insert(0, "src"); from features import load
COLS = ["amount_usd", "hours_since_last_txn", "distance_from_home_km", "account_balance_usd", "velocity_score", "merchant_risk_score"]
tr, te, y, orig = load(); full = pd.concat([tr, te], ignore_index=True)
yo = orig["is_fraud"].astype(int).values; no = len(orig)
rows_o, cols_o, rows_c, cols_c, off = [], [], [], [], 0
for c in COLS:
    ko = np.rint(orig[c].values * 100).astype(np.int64); kc = np.rint(full[c].values * 100).astype(np.int64)
    vocab = {v: i for i, v in enumerate(np.unique(ko))}
    io = np.array([vocab[v] for v in ko]); rows_o.append(np.arange(no)); cols_o.append(io + off)
    ic = pd.Series(kc).map(vocab); m = ic.notna().values
    rows_c.append(np.nonzero(m)[0]); cols_c.append(ic[m].astype(np.int64).values + off); off += len(vocab)
    print(f"{c:24s} orig values {len(vocab):6d}  comp rows with a match {m.mean():.3f}")
Xo = sparse.csr_matrix((np.ones(sum(map(len, rows_o)), np.int8), (np.concatenate(rows_o), np.concatenate(cols_o))), shape=(no, off))
Xc = sparse.csr_matrix((np.ones(sum(map(len, rows_c)), np.int8), (np.concatenate(rows_c), np.concatenate(cols_c))), shape=(len(full), off))
XoT = Xo.T.tocsc().astype(np.int16)
out = {k: np.zeros(len(full), np.float32) for k in ["fp_max", "fp_nbest", "fp_rate_best", "fp_rate_ge2", "fp_n_ge2", "fp_rate_ge3", "fp_n_ge3", "fp_rate_ge4", "fp_n_ge4"]}
prior = yo.mean(); t0 = time.time()
for s in range(0, len(full), 50000):
    M = (Xc[s:s+50000].astype(np.int16) @ XoT).tocsr()
    for i in range(M.shape[0]):
        a, b = M.indptr[i], M.indptr[i+1]
        if a == b:
            out["fp_rate_best"][s+i] = out["fp_rate_ge2"][s+i] = out["fp_rate_ge3"][s+i] = out["fp_rate_ge4"][s+i] = prior; continue
        cnt = M.data[a:b]; idx = M.indices[a:b]; mx = cnt.max(); best = idx[cnt == mx]
        out["fp_max"][s+i] = mx; out["fp_nbest"][s+i] = len(best); out["fp_rate_best"][s+i] = yo[best].mean()
        for k in (2, 3, 4):
            sel = idx[cnt >= k]; out[f"fp_n_ge{k}"][s+i] = len(sel)
            out[f"fp_rate_ge{k}"][s+i] = (yo[sel].sum() + prior * 5) / (len(sel) + 5)
    print(f"  rows {s+M.shape[0]:7d} ({time.time()-t0:.0f}s)", flush=True)
pd.DataFrame(out).to_parquet("cache/fingerprint.parquet")
F = pd.DataFrame(out).iloc[:len(tr)]; F["y"] = y
print("\nbest-match count distribution (train) and fraud rate:"); print(F.groupby("fp_max").y.agg(["size", "mean"]).round(4).to_string())
from sklearn.metrics import roc_auc_score
for c in ["fp_rate_best", "fp_rate_ge2", "fp_rate_ge3", "fp_rate_ge4"]: print(f"  AUC {c}: {roc_auc_score(y, F[c]):.4f}")
for k in (2, 3, 4):
    sub = F[F[f"fp_n_ge{k}"] > 0]
    print(f"  rows with >= {k} matching cols: {len(sub)} ({len(sub)/len(F):.3%}), AUC of fp_rate_ge{k} within them: {roc_auc_score(sub.y, sub[f'fp_rate_ge{k}']) if sub.y.nunique()>1 else float('nan'):.4f}")
