"""CV-track ideas on top of the v28 stack (wide + busya), scored on BOTH clean and full stacks (honest = clean):
C1) all newest members together: + alexchilton 3 new + yekenot RealMLP new version.
C2) re-tune the stacker C for the larger pool (229+ members): C in {0.015, 0.02, 0.05}.
C3) busya family filter: keep only busya's GLM-start boosters + GLMs + EBMs (drop its shallow GBDTs / NNs that duplicate our members)."""
import sys, numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
sys.path.insert(0, "src"); from features import folds
exec("\n".join(open("src/stack_wide.py").read().split("\n")[11:15]))
y = pd.read_csv("data/train.csv", usecols=["is_fraud"]).is_fraud.astype(int).values; F = folds(y); n = len(y)
fm = lambda s: np.array([roc_auc_score(y[b], s[b]) for _, b in F])
O = pd.read_parquet("cache/stack_O.parquet").astype(np.float64); leaky = pd.read_csv("cache/leaky_members.csv").iloc[:, 0].tolist()
Z = np.load("cache/busya_Z_oof.npy"); man = pd.read_csv("ext/busya/manifest.csv"); fam = list(man.family) + ["neural net"]
new = np.column_stack([z(np.load(f"ext/alex_new/oof_{k}.npy")) for k in ["3d3b857be7461ed5", "a275566d38126d4f", "f9c597c5e452c78b"]])
yk16 = z(pd.read_csv("ext/yk_tab_v16/oof_preds.csv").sort_values("id").is_fraud.values)
def cv(X, C=0.03):
    o = np.zeros(n)
    for a, b in F:
        mu, sd = X[a].mean(0), X[a].std(0) + 1e-9; o[b] = LogisticRegression(C=C, max_iter=5000, tol=1e-8).fit((X[a] - mu) / sd, y[a]).decision_function((X[b] - mu) / sd)
    return fm(o)
keepf = [j for j, f in enumerate(fam) if f in ("GLM-start booster", "GLM", "EBM")]
for nm, cols in [("clean", [k for k in O.columns if k not in leaky]), ("full", list(O.columns))]:
    base = np.column_stack([O[cols].values, Z]); B = cv(base); print(f"[{nm}] v28 stack {B.mean():.5f}", flush=True)
    rep = lambda t, r: print(f"[{nm}] {t:38s} {(r.mean()-B.mean())*1e5:+6.1f}e-5 ({sum(r > B)}/5) -> {r.mean():.5f}", flush=True)
    rep("C1 + alex3 + RealMLP new", cv(np.column_stack([base, new, yk16])))
    for C in (0.015, 0.02, 0.05): rep(f"C2 C={C}", cv(base, C))
    rep(f"C3 busya families GLM/boost/EBM ({len(keepf)})", cv(np.column_stack([O[cols].values, Z[:, keepf]])))
