"""Non-negative logistic stack (all member weights >= 0, L2 penalty), nested on the same folds, test inputs quantile-mapped.
Then mixes with the v6 (unconstrained) stack in logit-rank space. Writes subs/stack_nonneg.csv and subs/v7_mix_*.csv."""
import sys, numpy as np, pandas as pd
from scipy.optimize import minimize
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score
sys.path.insert(0, "src"); from features import folds
lam = float(next((a.split("=")[1] for a in sys.argv if a.startswith("lam=")), 1.0))
O = pd.read_parquet("cache/stack_O.parquet"); T = pd.read_parquet("cache/stack_T.parquet")
for k in T.columns:
    srt = np.sort(O[k].values); q = (rankdata(T[k]) - 0.5) / len(T); T[k] = np.interp(q * (len(srt) - 1), np.arange(len(srt)), srt)
y = pd.read_csv("data/train.csv", usecols=["is_fraud"]).is_fraud.astype(float).values; F = folds(y.astype(int))
def fit(X, yy):
    n, p = X.shape
    def f(theta):
        w, b = theta[:p], theta[p]; z = X @ w + b
        l = np.logaddexp(0, z) - yy * z; g = 1 / (1 + np.exp(-z)) - yy
        return l.mean() + lam * (w @ w) / (2 * n), np.r_[X.T @ g / n + lam * w / n, g.mean()]
    th0 = np.r_[np.full(p, 0.01), np.log(yy.mean() / (1 - yy.mean()))]
    r = minimize(f, th0, jac=True, method="L-BFGS-B", bounds=[(0, None)] * p + [(None, None)], options={"maxiter": 2000})
    return r.x[:p], r.x[p]
v6_oof = np.load("oof/stack_wide_plus_v3_mlm_qmap_C0.01_oof.npy"); v6_test = pd.read_csv("subs/stack_wide_plus_v3_mlm_qmap_C0.01.csv").is_fraud.values
oof = np.zeros(len(y)); fa = []
for a, b in F:
    mu, sd = O.iloc[a].mean(), O.iloc[a].std()
    w, b0 = fit(((O.iloc[a] - mu) / sd).values, y[a]); oof[b] = ((O.iloc[b] - mu) / sd).values @ w + b0
    fa.append(roc_auc_score(y[b], oof[b]))
print(f"non-negative stack lam={lam}: per-fold {np.round(fa,5).tolist()} fold-mean {np.mean(fa):.5f}")
mu, sd = O.mean(), O.std(); w, b0 = fit(((O - mu) / sd).values, y)
print("non-zero weights:", int((w > 1e-6).sum()), "of", len(w)); print(pd.Series(w, O.columns).sort_values(ascending=False).head(10).round(3).to_dict())
nn_test = ((T - mu) / sd).values @ w + b0
pd.DataFrame({"id": pd.read_csv("data/test.csv", usecols=["id"]).id, "is_fraud": 1 / (1 + np.exp(-nn_test))}).to_csv("subs/stack_nonneg.csv", index=False)
lg = lambda r: np.log(r / (1 - r)); rk = lambda v: lg((rankdata(v) - 0.5) / len(v))
for al in (0.5,):
    fm = []
    for a, b in F: fm.append(roc_auc_score(y[b], (1 - al) * rk(v6_oof[b]) + al * rk(oof[b])))
    print(f"mix v6/nonneg {1-al:.1f}/{al:.1f}: per-fold {np.round(fm,5).tolist()} fold-mean {np.mean(fm):.5f}")
    mt = (1 - al) * rk(v6_test) + al * rk(nn_test)
    pd.DataFrame({"id": pd.read_csv("data/test.csv", usecols=["id"]).id, "is_fraud": 1 / (1 + np.exp(-mt))}).to_csv(f"subs/v7_mix_{al}.csv", index=False)
from scipy.stats import spearmanr
print("test rank corr: v6 vs non-neg", round(spearmanr(v6_test, nn_test).correlation, 5), "| OOF rank corr", round(spearmanr(v6_oof, oof).correlation, 5))
