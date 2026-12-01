"""Follow-up of idea 1 (GAM stacker): more spline members (25/50/80) and the honesty check on the CLEAN stack (leaky members dropped)."""
import sys, numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import SplineTransformer
from sklearn.metrics import roc_auc_score
sys.path.insert(0, "src"); from features import folds
y = pd.read_csv("data/train.csv", usecols=["is_fraud"]).is_fraud.astype(int).values; F = folds(y); n = len(y)
fm = lambda s: np.array([roc_auc_score(y[b], s[b]) for _, b in F])
Od = pd.read_parquet("cache/stack_O.parquet").astype(np.float64); leaky = pd.read_csv("cache/leaky_members.csv").iloc[:, 0].tolist()
def lr(Xa, ya, Xb, C=0.03):
    mu, sd = Xa.mean(0), Xa.std(0) + 1e-9
    return LogisticRegression(C=C, max_iter=5000, tol=1e-7).fit((Xa - mu) / sd, ya).decision_function((Xb - mu) / sd)
for nm, cols in [("clean", [c for c in Od.columns if c not in leaky]), ("full", list(Od.columns))]:
    O = Od[cols].values; base = np.zeros(n)
    for a, b in F: base[b] = lr(O[a], y[a], O[b])
    B = fm(base); print(f"[{nm}] baseline {B.mean():.5f}", flush=True)
    top = np.argsort(-np.abs(LogisticRegression(C=0.03, max_iter=5000).fit((O - O.mean(0)) / O.std(0), y).coef_[0]))
    for K, C in [(25, 0.03), (50, 0.03), (80, 0.03), (50, 0.01)]:
        if nm == "full" and K == 25: continue
        o = np.zeros(n)
        for a, b in F:
            st = SplineTransformer(n_knots=5, degree=3, extrapolation="linear").fit(O[a][:, top[:K]])
            o[b] = lr(np.hstack([O[a], st.transform(O[a][:, top[:K]])]), y[a], np.hstack([O[b], st.transform(O[b][:, top[:K]])]), C=C)
        r = fm(o); print(f"[{nm}] GAM top {K} C={C}: {r.mean():.5f} ({(r.mean()-B.mean())*1e5:+.1f}e-5, {sum(r > B)}/5) per-fold diff {np.round((r-B)*1e5,1).tolist()}", flush=True)
