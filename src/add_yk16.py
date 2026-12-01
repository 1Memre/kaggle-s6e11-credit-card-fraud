"""yekenot RealMLP PyTabKit new version (OOF ~0.9503) vs the yk_tab member in the stack (0.95008). Leak test, then on the v28 stack
(wide + busya): replace yk_tab / add as extra; full and clean."""
import sys, numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
sys.path.insert(0, "src"); from features import folds
y = pd.read_csv("data/train.csv", usecols=["is_fraud"]).is_fraud.astype(int).values; F = folds(y); n = len(y)
fm = lambda s: np.array([roc_auc_score(y[b], s[b]) for _, b in F])
lg = lambda p: np.log(np.clip(p, 1e-7, 1 - 1e-7) / (1 - np.clip(p, 1e-7, 1 - 1e-7)))
new = lg(pd.read_csv("ext/yk_tab_v16/oof_preds.csv").sort_values("id").is_fraud.values)
O = pd.read_parquet("cache/stack_O.parquet").astype(np.float64); Z = np.load("cache/busya_Z_oof.npy")
print(f"new RealMLP OOF {roc_auc_score(y, new):.5f} folds {fm(new).round(4)}  old yk_tab {roc_auc_score(y, O['yk_tab']):.5f}  corr {np.corrcoef(new, O['yk_tab'])[0,1]:.4f}", flush=True)
raw = pd.read_csv("data/train.csv", usecols=["hours_since_last_txn"], dtype=str).hours_since_last_txn.values
fold = np.zeros(n, int)
for k, (_, b) in enumerate(F): fold[b] = k
g = pd.factorize(pd.Series(raw) + "#" + pd.Series(fold).astype(str))[0]; c = np.bincount(g); sm = np.bincount(g, weights=new)
gm = np.where(c[g] > 1, (sm[g] - new) / np.maximum(c[g] - 1, 1), new)
def cv(X, C=0.03):
    oof = np.zeros(n)
    for a, b in F:
        mu, sd = X[a].mean(0), X[a].std(0) + 1e-9; oof[b] = LogisticRegression(C=C, max_iter=5000, tol=1e-8).fit((X[a] - mu) / sd, y[a]).decision_function((X[b] - mu) / sd)
    return fm(oof)
print(f"leak jump {(cv(np.column_stack([O['gpt2'], new, gm])).mean() - cv(np.column_stack([O['gpt2'], new])).mean())*1e5:+.1f}e-5", flush=True)
leaky = pd.read_csv("cache/leaky_members.csv").iloc[:, 0].tolist()
for nm, cols in [("clean", [k for k in O.columns if k not in leaky]), ("full", list(O.columns))]:
    base = np.column_stack([O[cols].values, Z]); b0 = cv(base)
    rep = np.column_stack([O[[k for k in cols if k != "yk_tab"]].values, Z, new]); b1 = cv(rep)
    add = np.column_stack([base, new]); b2 = cv(add)
    print(f"[{nm}] v28 stack {b0.mean():.5f} | replace yk_tab {(b1.mean()-b0.mean())*1e5:+.1f}e-5 ({sum(b1>b0)}/5) | add {(b2.mean()-b0.mean())*1e5:+.1f}e-5 ({sum(b2>b0)}/5)", flush=True)
