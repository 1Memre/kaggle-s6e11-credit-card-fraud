"""Leak check for transductive self-distillation: same test on the CLEAN stack (leaky 10-fold members dropped), whose OOF is fold-honest."""
import numpy as np, pandas as pd, lightgbm as lgb
from sklearn.linear_model import LogisticRegression
src = open("src/lam_scaling.py").read(); exec(src.split("lams = ")[0])
O = pd.read_parquet("cache/stack_O.parquet").astype(np.float64); leaky = pd.read_csv("cache/leaky_members.csv").iloc[:, 0].tolist()
Xc = O[[c for c in O.columns if c not in leaky]].values; s_cl = np.zeros(n)
for a, b in F:
    mu, sd = Xc[a].mean(0), Xc[a].std(0) + 1e-9
    s_cl[b] = LogisticRegression(C=0.03, max_iter=5000, tol=1e-8).fit((Xc[a] - mu) / sd, y[a]).decision_function((Xc[b] - mu) / sd)
full = np.ones(n, bool); st = smooth_pool(smooth_pool(s_cl, H, 0.1, full), B, 0.1, full)
print(f"clean {fm(s_cl).mean():.5f}  clean+smooth {fm(st).mean():.5f}", flush=True); base = fm(st).mean()
X = pd.read_csv("data/train.csv").drop(columns=["id", "is_fraud"])
for c in X.columns:
    if not pd.api.types.is_numeric_dtype(X[c]) or X[c].dtype == bool: X[c] = X[c].astype(str).astype("category")
X["cH"] = pd.Series(H).map(pd.Series(H).value_counts()).values; X["cB"] = pd.Series(B).map(pd.Series(B).value_counts()).values
stu = np.zeros(n); rng2 = np.random.default_rng(1)
for f, (_, b) in enumerate(F):
    part = rng2.integers(0, 5, len(b))
    for p in range(5):
        tr, te = b[part != p], b[part == p]
        stu[te] = lgb.LGBMRegressor(n_estimators=600, learning_rate=0.05, num_leaves=63, min_child_samples=50, subsample=0.8, subsample_freq=1,
                                    colsample_bytree=0.8, n_jobs=4, verbose=-1).fit(X.iloc[tr], st[tr]).predict(X.iloc[te])
np.save("cache/distill_student_clean.npy", stu)
for bta in (0.1, 0.2, 0.3):
    f = fm(st + bta * (stu - st)); print(f"b {bta}: {(f.mean() - base)*1e5:+.1f}e-5  better {sum(f > fm(st))}/5", flush=True)
