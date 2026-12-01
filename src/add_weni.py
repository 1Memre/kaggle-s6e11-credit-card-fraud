"""Weni Mohamed BPE pack (7 members on GPT-2 BPE-digit features, same 5 folds). Leak test, then add to the v32-type stack (clean/full)."""
import sys, numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
src = open("src/nbr_smooth.py").read().split("S0 = St(")[0]; exec(src)
exec("\n".join(open("src/stack_wide.py").read().split("\n")[11:15]))
names = ["bpe_cat_d3", "bpe_cat_d5", "bpe_glm", "bpe_lgb_l4", "realmlp_bpe", "realmlp_bpe_v2", "tabm_bpe"]
W = {k: z(np.load(f"ext/weni/oof_weni_{k}.npy").astype(np.float64)) for k in names}
O = pd.read_parquet("cache/stack_O.parquet").astype(np.float64); leaky = pd.read_csv("cache/leaky_members.csv").iloc[:, 0].tolist(); Z = np.load("cache/busya_Z_oof.npy")
fold = np.zeros(n, int)
for k, (_, b) in enumerate(F): fold[b] = k
raw = pd.read_csv("data/train.csv", usecols=["hours_since_last_txn"], dtype=str).hours_since_last_txn.values
g = pd.factorize(pd.Series(raw) + "#" + pd.Series(fold).astype(str))[0]; cnt = np.bincount(g)
def cv(X, C=0.03):
    o = np.zeros(n)
    for a, b in F:
        mu, sd = X[a].mean(0), X[a].std(0) + 1e-9; o[b] = LogisticRegression(C=C, max_iter=5000, tol=1e-8).fit((X[a] - mu) / sd, y[a]).decision_function((X[b] - mu) / sd)
    return o
for k, w in W.items():
    sm_ = np.bincount(g, weights=w); gm = np.where(cnt[g] > 1, (sm_[g] - w) / np.maximum(cnt[g] - 1, 1), w)
    j = fm(cv(np.column_stack([O["gpt2"], w, gm]))).mean() - fm(cv(np.column_stack([O["gpt2"], w]))).mean()
    print(f"{k:16s} OOF {roc_auc_score(y, w):.5f} max corr {O.corrwith(pd.Series(w)).max():.4f} leak jump {j*1e5:+.1f}e-5", flush=True)
M = np.column_stack(list(W.values()))
for nm, cols in [("clean", [k for k in O.columns if k not in leaky]), ("full", list(O.columns))]:
    base = np.column_stack([O[cols].values, Z]); B = fm(cv(base)); r = fm(cv(np.column_stack([base, M])))
    print(f"[{nm}] v28-type {B.mean():.5f} -> + weni BPE (7) {r.mean():.5f} ({(r.mean()-B.mean())*1e5:+.1f}e-5, {sum(r > B)}/5) per-fold {np.round((r-B)*1e5,1).tolist()}", flush=True)
