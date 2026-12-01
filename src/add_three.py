"""Three new sources (18 Nov): kirderf independent nested stack (as a 5th FINAL-MIX component), megayak RealMLP + alexchilton CatBoost v33
(as stack members on top of the v32 stack). Honest checks: leak test for members; clean + full stack; nested 0.125-grid for the mix."""
import sys, itertools, numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
src = open("src/nbr_smooth.py").read().split("S0 = St(")[0]; exec(src)
exec("\n".join(open("src/stack_wide.py").read().split("\n")[11:15]))
kir = np.load("ext/kirderf/stack_nested_oof.npy").astype(np.float64); mlp = np.load("ext/megayak_mlp/mlp_oof.npy").astype(np.float64)
cat = z(np.load("ext/alex_new2/oof_5c81dd1f0c458e52.npy"))
for nm, v in [("kirderf stack", kir), ("megayak RealMLP", mlp), ("alex CatBoost v33", cat)]: print(f"{nm:20s} OOF {roc_auc_score(y, v):.5f} folds {fm(v).round(4)}", flush=True)
O = pd.read_parquet("cache/stack_O.parquet").astype(np.float64); leaky = pd.read_csv("cache/leaky_members.csv").iloc[:, 0].tolist()
print("kirderf corr with our stack", round(np.corrcoef(L(kir), L(np.load('oof/stack_v32_oof.npy')))[0, 1], 4), "| with gcv", round(np.corrcoef(L(kir), L(np.load('oof/gcv_replay_oof.npy')))[0, 1], 4), flush=True)
fold = np.zeros(n, int)
for k, (_, b) in enumerate(F): fold[b] = k
raw = pd.read_csv("data/train.csv", usecols=["hours_since_last_txn"], dtype=str).hours_since_last_txn.values
g = pd.factorize(pd.Series(raw) + "#" + pd.Series(fold).astype(str))[0]; c = np.bincount(g)
def cv(X, C=0.03):
    o = np.zeros(n)
    for a, b in F:
        mu, sd = X[a].mean(0), X[a].std(0) + 1e-9; o[b] = LogisticRegression(C=C, max_iter=5000, tol=1e-8).fit((X[a] - mu) / sd, y[a]).decision_function((X[b] - mu) / sd)
    return o
for nm, w in [("kirderf", L(kir)), ("megayak RealMLP", L(mlp)), ("alex CatBoost", cat)]:
    sm_ = np.bincount(g, weights=w); gm = np.where(c[g] > 1, (sm_[g] - w) / np.maximum(c[g] - 1, 1), w)
    print(f"leak jump {nm}: {(fm(cv(np.column_stack([O['gpt2'], w, gm]))).mean() - fm(cv(np.column_stack([O['gpt2'], w]))).mean())*1e5:+.1f}e-5", flush=True)
Z = np.load("cache/busya_Z_oof.npy")
for nm, cols in [("clean", [k for k in O.columns if k not in leaky]), ("full", list(O.columns))]:
    base = np.column_stack([O[cols].values, Z]); B = fm(cv(base)); r = fm(cv(np.column_stack([base, L(mlp), cat])))
    print(f"[{nm}] v28-type stack {B.mean():.5f} -> + megayak RealMLP + alex CatBoost {r.mean():.5f} ({(r.mean()-B.mean())*1e5:+.1f}e-5, {sum(r > B)}/5)", flush=True)
comps = [L(np.load("oof/stack_v32_oof.npy")), L(pd.read_csv("ext/sameer2/oof.csv").nested_winner.values), L(np.load("ext/gstack/wide_lm_stack_nested.npy")), L(np.load("oof/gcv_replay_oof.npy")), L(kir)]
Bm = fm(sum(w * cc for w, cc in zip((.125, .125, .25, .5), comps[:4]))); print(f"v32 mix {Bm.mean():.5f}", flush=True)
grid = [w for w in itertools.product(*[np.arange(0, 1.01, 0.125)] * 5) if abs(sum(w) - 1) < 1e-9]
A = np.array([fm(sum(wi * cc for wi, cc in zip(w, comps))) for w in grid])
nest = np.array([A[np.argmax(np.delete(A, f, 1).mean(1)), f] for f in range(5)])
print(f"+kirderf as 5th component: nested {nest.mean():.5f} ({(nest.mean()-Bm.mean())*1e5:+.1f}e-5, {sum(nest > Bm)}/5); best {grid[np.argmax(A.mean(1))]} {A.mean(1).max():.5f}", flush=True)
for wk in (0.125, 0.25):
    r = fm((1 - wk) * sum(w * cc for w, cc in zip((.125, .125, .25, .5), comps[:4])) + wk * comps[4]); print(f"v32 mix x{1-wk} + kirderf x{wk}: {r.mean():.5f} ({(r.mean()-Bm.mean())*1e5:+.1f}e-5, {sum(r > Bm)}/5)", flush=True)
