"""Shallow LightGBM residual stacker: init_score = LR-stack logit (fit on training folds), trees on [top-20 members + raw features]
learn only the correction. Honest outer folds; early stopping on an inner split of the training folds."""
import sys, numpy as np, pandas as pd, lightgbm as lgb
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
sys.path.insert(0, "src"); from features import folds, NUMS, BOOLS, CAT_STR
y = pd.read_csv("data/train.csv", usecols=["is_fraud"]).is_fraud.astype(int).values; F = folds(y)
Odf = pd.read_parquet("cache/stack_O.parquet").astype(np.float64); O = Odf.values
tr = pd.read_csv("data/train.csv"); R = tr[NUMS].astype(float).copy()
for c in BOOLS: R[c] = tr[c].astype(str).str.lower().eq("true").astype(int)
for c in CAT_STR: R[c] = pd.Categorical(tr[c]).codes
auc = {c: roc_auc_score(y, Odf[c]) for c in Odf.columns}; top = sorted(auc, key=auc.get, reverse=True)[:20]
X2 = np.column_stack([Odf[top].values, R.values])
lr_f, gb_f = [], []
for a, b in F:
    mu, sd = O[a].mean(0), O[a].std(0) + 1e-9; lr = LogisticRegression(C=0.03, max_iter=5000, tol=1e-8).fit((O[a] - mu) / sd, y[a])
    base_a, base_b = lr.decision_function((O[a] - mu) / sd), lr.decision_function((O[b] - mu) / sd); lr_f.append(roc_auc_score(y[b], base_b))
    i_tr, i_es = train_test_split(np.arange(len(a)), test_size=0.15, stratify=y[a], random_state=0)
    ds = lgb.Dataset(X2[a][i_tr], y[a][i_tr], init_score=base_a[i_tr]); dv = lgb.Dataset(X2[a][i_es], y[a][i_es], init_score=base_a[i_es])
    m = lgb.train(dict(objective="binary", learning_rate=0.02, num_leaves=4, min_data_in_leaf=2000, feature_fraction=0.5, bagging_fraction=0.7, bagging_freq=1,
                       lambda_l2=10, metric="auc", verbose=-1, num_threads=4), ds, 2000, valid_sets=[dv], callbacks=[lgb.early_stopping(100, verbose=False)])
    gb_f.append(roc_auc_score(y[b], base_b + m.predict(X2[b], raw_score=True))); print(f"fold: LR {lr_f[-1]:.5f} -> +trees {gb_f[-1]:.5f} (iters {m.best_iteration})", flush=True)
print(f"LR stack {np.mean(lr_f):.5f} | residual GBDT stack {np.mean(gb_f):.5f} better {sum(np.array(gb_f) > np.array(lr_f))}/5")
