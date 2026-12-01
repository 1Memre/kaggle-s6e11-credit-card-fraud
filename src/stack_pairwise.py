"""Stacker trained on an AUC surrogate: linear RankNet on member logits. For each outer fold, sample pairs (fraud, non-fraud) from the
training folds, fit logistic regression without intercept on (x_pos - x_neg) and its mirror, score = w.x. Compared with the L2 LR stack."""
import sys, numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
sys.path.insert(0, "src"); from features import folds
y = pd.read_csv("data/train.csv", usecols=["is_fraud"]).is_fraud.astype(int).values; F = folds(y)
O = pd.read_parquet("cache/stack_O.parquet").astype(np.float64).values
rng = np.random.default_rng(0)
def run(npairs, C, hard=0.0):
    fa_lr, fa_pw = [], []
    for a, b in F:
        mu, sd = O[a].mean(0), O[a].std(0) + 1e-9; Xa, Xb = (O[a] - mu) / sd, (O[b] - mu) / sd; ya = y[a]
        if not fa_lr or True:
            lr = LogisticRegression(C=0.03, max_iter=5000, tol=1e-8).fit(Xa, ya); fa_lr.append(roc_auc_score(y[b], lr.decision_function(Xb)))
        pos, neg = np.where(ya == 1)[0], np.where(ya == 0)[0]
        if hard > 0:   # oversample hard negatives: highest LR scores
            sc = lr.decision_function(Xa[neg]); top = neg[np.argsort(-sc)[: int(len(neg) * hard)]]
            neg_s = np.concatenate([rng.choice(neg, npairs // 2), rng.choice(top, npairs // 2)])
        else: neg_s = rng.choice(neg, npairs)
        D = Xa[rng.choice(pos, npairs)] - Xa[neg_s]
        Xp = np.vstack([D, -D]); yp = np.r_[np.ones(npairs), np.zeros(npairs)]
        pw = LogisticRegression(C=C, fit_intercept=False, max_iter=5000, tol=1e-8).fit(Xp, yp); fa_pw.append(roc_auc_score(y[b], Xb @ pw.coef_[0]))
    return np.mean(fa_lr), np.mean(fa_pw), sum(np.array(fa_pw) > np.array(fa_lr))
for npairs, C, hard in [(300000, 0.03, 0), (300000, 0.003, 0), (600000, 0.01, 0), (300000, 0.01, 0.1)]:
    l, p, b5 = run(npairs, C, hard); print(f"pairs {npairs} C {C} hard {hard}: LR stack {l:.5f}  pairwise {p:.5f}  better {b5}/5", flush=True)
