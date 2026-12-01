"""(a) kNN smoothing: neighbours = k nearest rows in a standardized feature space (rank-normalized numerics + one-hot-ish cat codes),
searched among SAME-FOLD train rows only (honest), on top of v22-style smoothing. (b) per-component smoothing before mixing."""
import time, numpy as np, pandas as pd
from sklearn.neighbors import NearestNeighbors
src = open("src/nbr_smooth3.py").read(); exec(src.split("st0 = smooth(")[0])
st22 = smooth(smooth(s[:n], raw["hours_since_last_txn"].values, 0.1), raw["account_balance_usd"].str.split(".").str[0].values, 0.1)
cur = fm(st22); print("v18a", base.mean().round(5), "| v22 (CV)", cur.mean().round(5), flush=True)
# ---- (a) kNN
tr = pd.read_csv("data/train.csv"); num = [c for c in tr.select_dtypes(include="number").columns if c not in ("id", "is_fraud")]
Z = np.column_stack([rankdata(tr[c].astype(float)) / n for c in num]).astype(np.float32)
idx = np.zeros((n, 20), np.int64); t0 = time.time()
for f in range(5):
    b = F[f][1]; nn = NearestNeighbors(n_neighbors=21, n_jobs=4).fit(Z[b]); _, I = nn.kneighbors(Z[b]); idx[b] = b[I[:, 1:]]
    print(f"knn fold {f} done ({time.time()-t0:.0f}s)", flush=True)
for kk in (5, 10, 20):
    mean_nb = st22[idx[:, :kk]].mean(1); A = np.array([fm(st22 + lam * (mean_nb - st22)) for lam in (0.0, 0.05, 0.1, 0.2, 0.3)])
    nest = [A[np.argmax(np.delete(A, f, 1).mean(1)), f] for f in range(5)]
    print(f"kNN k={kk}: nested {np.mean(nest):.5f} better {sum(np.array(nest) > cur)}/5 picks {[ (0.0,0.05,0.1,0.2,0.3)[np.argmax(np.delete(A, f, 1).mean(1))] for f in range(5)]}")
# ---- (b) per-component smoothing before mixing
comps = [(S0, .125), (sam2, .125), (g12, .25), (gcv, .5)]
def sm22(x): return smooth(smooth(x, raw["hours_since_last_txn"].values, 0.1), raw["account_balance_usd"].str.split(".").str[0].values, 0.1)
pre = sum(w * sm22(p[0]) for p, w in comps); f = fm(pre); print(f"per-component smoothing then mix: {f.mean():.5f} better-than-v22 {sum(f > cur)}/5")
f2 = fm(sm22(pre)); print(f"per-component + again after mix: {f2.mean():.5f} better-than-v22 {sum(f2 > cur)}/5")
