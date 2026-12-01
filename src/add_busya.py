"""busyaprime bank (52 members, 'shared 5-fold split' + TabM). Shape/scale check, per-member leak test (same-fold group-mean jump next to gpt2),
then add (all / leak-free subset) to the full and clean wide stacks."""
import sys, numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
sys.path.insert(0, "src"); from features import folds
y = pd.read_csv("data/train.csv", usecols=["is_fraud"]).is_fraud.astype(int).values; F = folds(y); n = len(y)
fm = lambda s: np.array([roc_auc_score(y[b], s[b]) for _, b in F])
lg = lambda p: np.log(np.clip(p, 1e-7, 1 - 1e-7) / (1 - np.clip(p, 1e-7, 1 - 1e-7)))
man = pd.read_csv("ext/busya/manifest.csv"); oo = np.load("ext/busya/oof.npy"); tt = np.load("ext/busya/test.npy")
print("oof", oo.shape, oo.dtype, "test", tt.shape, "range", float(oo.min()), float(oo.max()), flush=True)
if oo.shape[0] != n: oo = oo.T; tt = tt.T
names = list(man.name) + ["tabm_extra"]; M = np.column_stack([oo, np.load("ext/busya/tabm_oof.npy")]) if oo.shape[1] == len(man) else oo
Mt = np.column_stack([tt, np.load("ext/busya/tabm_test.npy")]) if tt.shape[1] == len(man) else tt
names = names[:M.shape[1]]
Z = np.column_stack([lg(M[:, j]) if M[:, j].min() >= 0 and M[:, j].max() <= 1 else M[:, j] for j in range(M.shape[1])])
O = pd.read_parquet("cache/stack_O.parquet").astype(np.float64); ref = O["gpt2"].values
raw = pd.read_csv("data/train.csv", usecols=["hours_since_last_txn"], dtype=str).hours_since_last_txn.values
fold = np.zeros(n, int)
for k, (_, b) in enumerate(F): fold[b] = k
g = pd.factorize(pd.Series(raw) + "#" + pd.Series(fold).astype(str))[0]; c = np.bincount(g)
def cv(X, C=0.03):
    oof = np.zeros(n)
    for a, b in F:
        mu, sd = X[a].mean(0), X[a].std(0) + 1e-9; oof[b] = LogisticRegression(C=C, max_iter=5000, tol=1e-8).fit((X[a] - mu) / sd, y[a]).decision_function((X[b] - mu) / sd)
    return fm(oof)
l0 = {}; leak = []
for j, nm in enumerate(names):
    w = Z[:, j]; sm = np.bincount(g, weights=w); gm = np.where(c[g] > 1, (sm[g] - w) / np.maximum(c[g] - 1, 1), w)
    j0 = cv(np.column_stack([ref, w])).mean(); j1 = cv(np.column_stack([ref, w, gm])).mean(); jump = (j1 - j0) * 1e5
    if jump > 10: leak.append(j)
    print(f"{nm:28s} OOF {roc_auc_score(y, w):.5f} corr-max {O.corrwith(pd.Series(w)).max():.4f} leak-jump {jump:+.1f}e-5", flush=True)
print("leaky members:", [names[j] for j in leak], flush=True)
ok = [j for j in range(len(names)) if j not in leak]
np.save("cache/busya_Z_oof.npy", Z); np.save("cache/busya_ok.npy", np.array(ok))
leaky = pd.read_csv("cache/leaky_members.csv").iloc[:, 0].tolist(); clean = [k for k in O.columns if k not in leaky]
for nm, cols in [("clean", clean), ("full", list(O.columns))]:
    b0 = cv(O[cols].values); b1 = cv(np.column_stack([O[cols].values, Z[:, ok]]))
    print(f"{nm:5s} stack {b0.mean():.5f} -> +busya ({len(ok)}) {b1.mean():.5f} ({(b1.mean()-b0.mean())*1e5:+.1f}e-5, {sum(b1 > b0)}/5) per-fold {np.round((b1-b0)*1e5,1).tolist()}", flush=True)
