"""v2 models on wide TE (cache/te2_*). Usage: python src/run_v2.py MODE [--seed=N] [--leaves=4] [--lr=0.05]
MODE: lgb (shallow LightGBM) | xgb (depth-2 XGBoost) | glm (logistic regression on logit-TE + one-hot) | glmlgb (LightGBM boosted from GLM logit)
Early stopping uses a 10% split of the TRAINING rows (not the scored fold)."""
import sys, time, warnings, numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from scipy import sparse
sys.path.insert(0, "src"); from features import *; from te2 import load_fold
warnings.filterwarnings("ignore")
mode = sys.argv[1]
opt = dict(a[2:].split("=") for a in sys.argv[2:] if a.startswith("--") and "=" in a)
seed = int(opt.get("seed", 0)); leaves = int(opt.get("leaves", 4)); lr = float(opt.get("lr", 0.05)); C = float(opt.get("C", 0.3))
tag = f"v2_{mode}" + (f"_l{leaves}" if mode in ("lgb", "glmlgb") else "") + ("_oi" if "--oofinit" in sys.argv else "") + (f"_lr{lr}" if lr != 0.05 else "") + f"_s{seed}"
logit = lambda p: np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6)))

tr, te, y, _ = load(); n = len(tr)
rc = pd.read_parquet("cache/raw_cents.parquet")
tr = pd.concat([tr, rc.iloc[:n].reset_index(drop=True)], axis=1); te = pd.concat([te.reset_index(drop=True), rc.iloc[n:].reset_index(drop=True)], axis=1)
tr, te = to_category(tr, te, CAT_STR)
RAW = [c for c in tr.columns if c != "id"]
onehot = OneHotEncoder(handle_unknown="ignore").fit(pd.concat([tr, te])[CAT_STR].astype(str))

def glm_fit(A, B, T, a, b):
    LA, LB, LT = logit(A.values), logit(B.values), logit(T.values)
    sc = StandardScaler().fit(LA)
    mk = lambda L, df: sparse.hstack([sparse.csr_matrix(sc.transform(L)), onehot.transform(df[CAT_STR].astype(str))]).tocsr()
    MA, MB, MT = mk(LA, tr.iloc[a]), mk(LB, tr.iloc[b]), mk(LT, te)
    m = LogisticRegression(C=C, max_iter=3000, tol=1e-6).fit(MA, y[a])
    zA = m.decision_function(MA)
    if "--oofinit" in sys.argv:  # train-part GLM logits out-of-fold (inner 5 folds), so trees see honest residuals
        from sklearn.model_selection import StratifiedKFold
        zA = np.zeros(len(a))
        for ia_, ib_ in StratifiedKFold(5, shuffle=True, random_state=SEED + 20).split(np.zeros(len(a)), y[a]):
            zA[ib_] = LogisticRegression(C=C, max_iter=3000, tol=1e-6).fit(MA[ia_], y[a][ia_]).decision_function(MA[ib_])
    return zA, m.decision_function(MB), m.decision_function(MT)

oof = np.zeros(n); pt = np.zeros(len(te)); t0 = time.time()
for f, (a, b) in enumerate(folds(y)):
    A, B, T = load_fold(f)
    if mode == "glm":
        _, zb, zt = glm_fit(A, B, T, a, b)
        oof[b] = 1 / (1 + np.exp(-zb)); pt += 1 / (1 + np.exp(-zt)) / 5
        print(f"{tag} fold {f}: {roc_auc_score(y[b], oof[b]):.5f} ({time.time()-t0:.0f}s)", flush=True); continue
    Xa = pd.concat([tr.iloc[a][RAW].reset_index(drop=True), A], axis=1)
    Xb = pd.concat([tr.iloc[b][RAW].reset_index(drop=True), B], axis=1)
    Xt = pd.concat([te[RAW].reset_index(drop=True), T], axis=1)
    ia, ie = train_test_split(np.arange(len(a)), test_size=0.1, stratify=y[a], random_state=seed * 10 + f)
    if mode in ("lgb", "glmlgb"):
        import lightgbm as lgb
        init_a = init_b = init_t = None
        if mode == "glmlgb": init_a, init_b, init_t = glm_fit(A, B, T, a, b)
        m = lgb.LGBMClassifier(objective="binary", learning_rate=lr, num_leaves=leaves, min_child_samples=100, subsample=0.8,
                               subsample_freq=1, colsample_bytree=0.5, reg_lambda=1.0, n_estimators=30000, verbose=-1,
                               n_jobs=-1, random_state=seed)
        m.fit(Xa.iloc[ia], y[a][ia], init_score=None if init_a is None else init_a[ia],
              eval_set=[(Xa.iloc[ie], y[a][ie])], eval_init_score=None if init_a is None else [init_a[ie]],
              eval_metric="auc", callbacks=[lgb.early_stopping(300, verbose=False)])
        rb, rt = m.predict(Xb, raw_score=True), m.predict(Xt, raw_score=True)
        if init_b is not None: rb, rt = rb + init_b, rt + init_t
        oof[b] = 1 / (1 + np.exp(-rb)); pt += 1 / (1 + np.exp(-rt)) / 5; it = m.best_iteration_
    else:
        import xgboost as xgb
        m = xgb.XGBClassifier(n_estimators=30000, learning_rate=lr, max_depth=2, subsample=0.8, colsample_bytree=0.5,
                              min_child_weight=5, reg_lambda=1.0, tree_method="hist", enable_categorical=True, max_cat_to_onehot=1,
                              eval_metric="auc", early_stopping_rounds=300, n_jobs=-1, random_state=seed)
        m.fit(Xa.iloc[ia], y[a][ia], eval_set=[(Xa.iloc[ie], y[a][ie])], verbose=False)
        oof[b] = m.predict_proba(Xb)[:, 1]; pt += m.predict_proba(Xt)[:, 1] / 5; it = m.best_iteration
    print(f"{tag} fold {f}: {roc_auc_score(y[b], oof[b]):.5f} iters {it} ({time.time()-t0:.0f}s)", flush=True)
folds_auc = [roc_auc_score(y[b], oof[b]) for _, b in folds(y)]
print(f"{tag} CV AUC {roc_auc_score(y, oof):.5f}  fold-mean {np.mean(folds_auc):.5f}")
np.save(f"oof/{tag}_oof.npy", oof); np.save(f"oof/{tag}_test.npy", pt)
