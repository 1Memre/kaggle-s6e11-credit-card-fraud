"""Idea: public lm7 GPT-2 target-first files keep, for fold-0 rows, log P(x | y) for BOTH labels and 10 column orders
(ext/lm7/lm7_oof_f0.npy, shape (n0, 10, 2)). Our stacks only use the log-odds. Unused info: row density log P(x) and the spread of
the per-order log-odds. Test on fold-0 rows only (nested 5-fold inside them): does v13a + these features beat v13a alone?"""
import sys, numpy as np, pandas as pd, lightgbm as lgb
from scipy.stats import rankdata
from scipy.special import logsumexp
from sklearn.model_selection import StratifiedKFold
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
sys.path.insert(0, "src"); from features import folds
y = pd.read_csv("data/train.csv", usecols=["is_fraud"]).is_fraud.astype(int).values; F = folds(y); b0 = F[0][1]
L = lambda n: np.load(f"oof/{n}_oof.npy")
lg = lambda r: np.log(r / (1 - r)); rk = lambda v: lg((rankdata(v) - 0.5) / len(v))
S = {"all03": L("stack_wide_plus_v3_mlm_qmap_q17_gp_gp2_qc_C0.03"), "sam2": pd.read_csv("ext/sameer2/oof.csv").nested_winner.values,
     "g12": np.load("ext/gstack/wide_lm_stack_nested.npy").astype(float)}
v13 = .25 * rk(S["all03"][b0]) + .25 * rk(S["sam2"][b0]) + .5 * rk(S["g12"][b0]); yy = y[b0]
A = np.load("ext/lm7/lm7_oof_f0.npy").astype(np.float64)            # (n0, 10, 2)
lo5 = np.load("ext/lm7/lm7_oof_5fold.npy")[b0]
d = A[:, :, 0] - A[:, :, 1]; c = np.corrcoef(d.mean(1), lo5)[0, 1]
if c < 0: A = A[:, :, ::-1]; d = -d
print(f"label column check: corr(per-order log-odds mean, lm7 5-fold log-odds) = {abs(c):.4f}; lm7 fold-0 AUC {roc_auc_score(yy, lo5):.5f}")
lpT, lpF = logsumexp(A[:, :, 0], 1), logsumexp(A[:, :, 1], 1); prior = yy.mean()
X = pd.DataFrame({"v13": v13, "lo": lpT - lpF, "dens": np.logaddexp(lpT + np.log(prior), lpF + np.log(1 - prior)),
                  "lpF": lpF, "lo_std": d.std(1), "lo_rng": d.max(1) - d.min(1), "lpT_std": A[:, :, 0].std(1), "lpF_std": A[:, :, 1].std(1)})
print("single-feature AUC:", {k: round(max(roc_auc_score(yy, v), 1 - roc_auc_score(yy, v)), 4) for k, v in X.items()})
def cv(cols, kind):
    p = np.zeros(len(yy))
    for a, b in StratifiedKFold(5, shuffle=True, random_state=7).split(X, yy):
        Z = X[cols].values
        if kind == "lr":
            mu, sd = Z[a].mean(0), Z[a].std(0) + 1e-9; Zs = (Z - mu) / sd
            Zs = np.column_stack([Zs] + [Zs[:, 0] * Zs[:, j] for j in range(1, Zs.shape[1])])   # v13 x feature interactions
            p[b] = LogisticRegression(C=0.1, max_iter=2000).fit(Zs[a], yy[a]).decision_function(Zs[b])
        else:
            m = lgb.LGBMClassifier(n_estimators=300, learning_rate=0.03, num_leaves=4, min_child_samples=400, subsample=0.8, subsample_freq=1, verbose=-1, n_jobs=4)
            p[b] = m.fit(Z[a], yy[a]).predict(Z[b], raw_score=True)
    return roc_auc_score(yy, p)
print(f"v13a alone (fold 0): {roc_auc_score(yy, v13):.5f}")
for cols in [["v13"], ["v13", "lo"], ["v13", "dens"], ["v13", "lo_std", "lo_rng"], ["v13", "dens", "lpF", "lo_std", "lo_rng", "lpT_std", "lpF_std"]]:
    print(f"{'+'.join(cols):55s} LR {cv(cols, 'lr'):.5f}   LGBM {cv(cols, 'lgb'):.5f}", flush=True)
