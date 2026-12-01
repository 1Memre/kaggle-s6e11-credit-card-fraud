"""Out-of-box idea: transductive self-distillation. Label-free: within each fold, a student LGBM learns X -> v22 logit on 4/5 of the
fold's rows and predicts the other 1/5 (cross-fit). Student = smooth version of the ensemble in feature space. Blend v22 + b*(student-v22)."""
import numpy as np, pandas as pd, lightgbm as lgb
src = open("src/lam_scaling.py").read(); exec(src.split("lams = ")[0])
full = np.ones(n, bool); st = smooth_pool(smooth_pool(s[:n], H, 0.1, full), B, 0.1, full); base = fm(st).mean(); print(f"v22 {base:.5f}", flush=True)
X = pd.read_csv("data/train.csv").drop(columns=["id", "is_fraud"])
for c in X.columns:
    if not pd.api.types.is_numeric_dtype(X[c]) or X[c].dtype == bool: X[c] = X[c].astype(str).astype("category")
X["cH"] = pd.Series(H).map(pd.Series(H).value_counts()).values; X["cB"] = pd.Series(B).map(pd.Series(B).value_counts()).values
stu = np.zeros(n); rng2 = np.random.default_rng(1)
for f, (_, b) in enumerate(F):
    part = rng2.integers(0, 5, len(b))
    for p in range(5):
        tr, te = b[part != p], b[part == p]
        m = lgb.LGBMRegressor(n_estimators=600, learning_rate=0.05, num_leaves=63, min_child_samples=50, subsample=0.8, subsample_freq=1,
                              colsample_bytree=0.8, n_jobs=4, verbose=-1).fit(X.iloc[tr], st[tr])
        stu[te] = m.predict(X.iloc[te])
    print("fold", f, "done", flush=True)
np.save("cache/distill_student.npy", stu)
print("student alone", round(fm(stu).mean(), 5), " corr", round(np.corrcoef(stu, st)[0, 1], 4))
for bta in (0.05, 0.1, 0.2, 0.3, 0.5): print(f"b {bta}: {(fm(st + bta * (stu - st)).mean() - base)*1e5:+.1f}e-5", flush=True)
