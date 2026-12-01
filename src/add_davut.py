"""DavutKursun 'One Model, No Public Inputs' (own encoders, XGB boosted from a GLM, 4-encoder-seed bag; CV 0.95069).
Fold check vs our folds, leak test, then (1) as stack member(s) on the v32 stack (clean/full), (2) as a 5th final-mix component."""
import sys, itertools, numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
src = open("src/nbr_smooth.py").read().split("S0 = St(")[0]; exec(src)
exec("\n".join(open("src/stack_wide.py").read().split("\n")[11:15]))
bag = pd.read_csv("ext/davut/oof_xgb_glm_bag.csv").sort_values("id"); single = pd.read_csv("ext/davut/oof_single.csv").sort_values("id")
fold = np.zeros(n, int)
for k, (_, b) in enumerate(F): fold[b] = k
print("fold column vs ours: identical partition =", pd.crosstab(bag["fold"].values, fold).astype(bool).sum(1).max() == 1, flush=True)
cols_s = [c for c in single.columns if c not in ("id", "fold")]; print("single columns:", cols_s, flush=True)
mem = {"davut_bag": z(bag["pred"].values.astype(np.float64))}
for c in cols_s: mem[f"davut_{c}"] = z(single[c].values.astype(np.float64))
for k, v in mem.items(): print(f"{k:24s} OOF {roc_auc_score(y, v):.5f}", flush=True)
O = pd.read_parquet("cache/stack_O.parquet").astype(np.float64); leaky = pd.read_csv("cache/leaky_members.csv").iloc[:, 0].tolist(); Z = np.load("cache/busya_Z_oof.npy")
raw = pd.read_csv("data/train.csv", usecols=["hours_since_last_txn"], dtype=str).hours_since_last_txn.values
g = pd.factorize(pd.Series(raw) + "#" + pd.Series(fold).astype(str))[0]; cnt = np.bincount(g)
def cv(X, C=0.03):
    o = np.zeros(n)
    for a, b in F:
        mu, sd = X[a].mean(0), X[a].std(0) + 1e-9; o[b] = LogisticRegression(C=C, max_iter=5000, tol=1e-8).fit((X[a] - mu) / sd, y[a]).decision_function((X[b] - mu) / sd)
    return o
for k, w in mem.items():
    sm_ = np.bincount(g, weights=w); gm = np.where(cnt[g] > 1, (sm_[g] - w) / np.maximum(cnt[g] - 1, 1), w)
    print(f"leak jump {k}: {(fm(cv(np.column_stack([O['gpt2'], w, gm]))).mean() - fm(cv(np.column_stack([O['gpt2'], w]))).mean())*1e5:+.1f}e-5; max corr with stack {O.corrwith(pd.Series(w)).max():.4f}", flush=True)
W = np.column_stack(list(mem.values()))
for nm, cols in [("clean", [k for k in O.columns if k not in leaky]), ("full", list(O.columns))]:
    base = np.column_stack([O[cols].values, Z]); B = fm(cv(base)); r = fm(cv(np.column_stack([base, W])))
    print(f"[{nm}] v28-type {B.mean():.5f} -> + davut ({W.shape[1]}) {r.mean():.5f} ({(r.mean()-B.mean())*1e5:+.1f}e-5, {sum(r > B)}/5)", flush=True)
comps = [L(np.load("oof/stack_v32_oof.npy")), L(pd.read_csv("ext/sameer2/oof.csv").nested_winner.values), L(np.load("ext/gstack/wide_lm_stack_nested.npy")), L(np.load("oof/gcv_replay_oof.npy")), L(mem["davut_bag"])]
Bm = fm(sum(w * c for w, c in zip((.125, .125, .25, .5), comps[:4]))); print(f"v32 mix {Bm.mean():.5f}", flush=True)
for wk in (0.0625, 0.125):
    r = fm((1 - wk) * sum(w * c for w, c in zip((.125, .125, .25, .5), comps[:4])) + wk * comps[4]); print(f"mix x{1-wk} + davut bag x{wk}: {(r.mean()-Bm.mean())*1e5:+.1f}e-5 ({sum(r > Bm)}/5)", flush=True)
