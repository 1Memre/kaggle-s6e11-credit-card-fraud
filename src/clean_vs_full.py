"""Public-board check of the 9 leaky members: our full stack (176 members) vs the clean stack (167; leaky ones from cache/leaky_members.csv
removed). Same L2 LR (C=0.03), full refit for test. Writes subs/stack_full.csv and subs/stack_clean.csv."""
import sys, numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from scipy.stats import spearmanr
sys.path.insert(0, "src"); from features import folds
y = pd.read_csv("data/train.csv", usecols=["is_fraud"]).is_fraud.astype(int).values; F = folds(y); ids = pd.read_csv("data/test.csv", usecols=["id"]).id.values
O = pd.read_parquet("cache/stack_O.parquet").astype(np.float64); T = pd.read_parquet("cache/stack_T.parquet").astype(np.float64)
leaky = pd.read_csv("cache/leaky_members.csv").iloc[:, 0].tolist(); print("leaky:", leaky)
out = {}
for nm, cols in [("full", list(O.columns)), ("clean", [c for c in O.columns if c not in leaky])]:
    fa = []
    for a, b in F:
        mu, sd = O[cols].iloc[a].mean(), O[cols].iloc[a].std(); m = LogisticRegression(C=0.03, max_iter=5000, tol=1e-8).fit((O[cols].iloc[a] - mu) / sd, y[a])
        fa.append(roc_auc_score(y[b], m.decision_function((O[cols].iloc[b] - mu) / sd)))
    mu, sd = O[cols].mean(), O[cols].std(); m = LogisticRegression(C=0.03, max_iter=5000, tol=1e-8).fit((O[cols] - mu) / sd, y)
    t = m.predict_proba((T[cols] - mu) / sd)[:, 1]; out[nm] = t
    pd.DataFrame({"id": ids, "is_fraud": t}).to_csv(f"subs/stack_{nm}.csv", index=False); print(f"{nm}: {len(cols)} members CV {np.mean(fa):.5f}")
print("test rank corr full vs clean:", round(spearmanr(out["full"], out["clean"]).correlation, 6))
