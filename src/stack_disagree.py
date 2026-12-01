"""Member disagreement as an extra stack input: per row, std and IQR of the standardized member logits (label-free), plus
interactions with the LR-stack logit. Two-stage honest CV: stage-1 LR stack on training folds, stage-2 small LR on
[stack logit, disagreement, stack*disagreement] fitted on the same training folds' inner OOF."""
import sys, numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
sys.path.insert(0, "src"); from features import folds
y = pd.read_csv("data/train.csv", usecols=["is_fraud"]).is_fraud.astype(int).values; F = folds(y)
O = pd.read_parquet("cache/stack_O.parquet").astype(np.float64).values
Z = (O - O.mean(0)) / O.std(0); sdv = Z.std(1); iqr = np.percentile(Z, 75, axis=1) - np.percentile(Z, 25, axis=1); mean_z = Z.mean(1)
lrf = lambda X, yy, C=0.03: LogisticRegression(C=C, max_iter=5000, tol=1e-8).fit(X, yy)
base, new = [], []
for a, b in F:
    mu, sd = O[a].mean(0), O[a].std(0) + 1e-9; Xa, Xb = (O[a] - mu) / sd, (O[b] - mu) / sd
    m = lrf(Xa, y[a]); sb = m.decision_function(Xb); base.append(roc_auc_score(y[b], sb))
    sa = np.zeros(len(a))                                                     # inner OOF stack logit for the training folds
    for ia, ib in StratifiedKFold(4, shuffle=True, random_state=1).split(Xa, y[a]): sa[ib] = lrf(Xa[ia], y[a][ia]).decision_function(Xa[ib])
    feat = lambda s, idx: np.column_stack([s, sdv[idx], iqr[idx], s * sdv[idx], s * iqr[idx]])
    A, B = feat(sa, a), feat(sb, b); m2 = LogisticRegression(C=1.0, max_iter=3000).fit((A - A.mean(0)) / A.std(0), y[a])
    new.append(roc_auc_score(y[b], m2.decision_function((B - A.mean(0)) / A.std(0)))); print(f"fold {base[-1]:.5f} -> {new[-1]:.5f}", flush=True)
print(f"LR stack {np.mean(base):.5f} | + disagreement {np.mean(new):.5f} better {sum(np.array(new) > np.array(base))}/5")
