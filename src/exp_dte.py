"""LightGBM (lr .06) on basic features + cached digit TE. Usage: python src/exp_dte.py [subset: all|nodec|noexact|noint|none]"""
import sys, time, warnings, numpy as np, pandas as pd, lightgbm as lgb
from sklearn.metrics import roc_auc_score
sys.path.insert(0, "src"); from features import *; from digit_te import load_fold
warnings.filterwarnings("ignore")
mode = sys.argv[1] if len(sys.argv) > 1 else "all"
tr, te, y, _ = load(); tr, te = add_basic(tr), add_basic(te); tr, te = to_category(tr, te, CAT_STR)
feats = [c for c in tr.columns if c != "id"]
oof = np.zeros(len(tr)); t0 = time.time()
for f, (a, b) in enumerate(folds(y)):
    A, B, _ = load_fold(f)
    drop = {"nodec": "_dec_te", "noexact": "_exact_te", "noint": "_int_te"}.get(mode)
    cols = [] if mode == "none" else [c for c in A.columns if not (drop and c.endswith(drop))]
    Xa = pd.concat([tr.iloc[a][feats].reset_index(drop=True), A[cols]], axis=1)
    Xb = pd.concat([tr.iloc[b][feats].reset_index(drop=True), B[cols]], axis=1)
    m = lgb.LGBMClassifier(objective="binary", learning_rate=0.06, num_leaves=63, min_child_samples=100, subsample=0.8,
                           subsample_freq=1, colsample_bytree=0.6, reg_lambda=1.0, n_estimators=10000, verbose=-1, n_jobs=-1)
    m.fit(Xa, y[a], eval_set=[(Xb, y[b])], eval_metric="auc", callbacks=[lgb.early_stopping(200, verbose=False)])
    oof[b] = m.predict_proba(Xb)[:, 1]
print(f"[dte {mode}] CV AUC {roc_auc_score(y, oof):.5f} nfeat {Xa.shape[1]} ({time.time()-t0:.0f}s)")
