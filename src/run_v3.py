"""v3 models on te3 encodings + value counts. Usage: python src/run_v3.py KIND [--glm=gen|ohk] [--seed=N] [--leaves=4] [--lr=0.05] [--C=0.3] [--minf=200]
KIND: glm (GLM only) | lgb | xgb | cat  -> trees boosted from the GLM's logit (init score / base margin / baseline).
Add --plain to train trees WITHOUT the GLM start. Early stopping on a 10% split of the training rows."""
import sys, time, warnings, numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from scipy import sparse
sys.path.insert(0, "src"); from features import *; from te3 import load_fold
warnings.filterwarnings("ignore")
kind = sys.argv[1]
opt = dict(a[2:].split("=") for a in sys.argv[2:] if a.startswith("--") and "=" in a)
glm = opt.get("glm", "gen"); seed = int(opt.get("seed", 0)); leaves = int(opt.get("leaves", 4)); lr = float(opt.get("lr", 0.05))
C = float(opt.get("C", 0.3)); minf = int(opt.get("minf", 200)); plain = "--plain" in sys.argv
tag = f"v3_{kind}_{glm}" + ("_fp" if "--fp" in sys.argv else "") + ("_teach" if "--teacher" in sys.argv else "") + ("_plain" if plain else "") + (f"_l{leaves}" if kind in ("lgb", "cat") else "") + (f"_C{C}" if C != 0.3 else "") + f"_s{seed}"
logit = lambda p: np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6)))

tr, te, y, _ = load(); n = len(tr)
cnt = pd.read_parquet("cache/counts3.parquet"); rc = pd.read_parquet("cache/raw_cents.parquet")
side = pd.concat([cnt, rc] + ([pd.read_parquet("cache/fingerprint.parquet")] if "--fp" in sys.argv else [])
                 + ([pd.read_parquet("cache/teacher.parquet")] if "--teacher" in sys.argv else []), axis=1)
tr = pd.concat([tr, side.iloc[:n].reset_index(drop=True)], axis=1); te = pd.concat([te.reset_index(drop=True), side.iloc[n:].reset_index(drop=True)], axis=1)
tr, te = to_category(tr, te, CAT_STR)
RAW = [c for c in tr.columns if c != "id"]
full = pd.concat([tr, te], ignore_index=True)
OH = OneHotEncoder(handle_unknown="ignore").fit(full[CAT_STR].astype(str))
if glm == "ohk":  # one-hot of frequent values of every key, fitted jointly with the TE logits
    K = np.load("cache/keys3.npz"); KN = list(K.keys())
    KM = np.column_stack([K[k] for k in KN])
    OHK = OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=minf).fit(KM)
    KX = OHK.transform(KM).tocsr(); print("one-hot key columns:", KX.shape[1], flush=True)

def glm_fit(A, B, T, a, b):
    LA, LB, LT = logit(A.values), logit(B.values), logit(T.values); sc = StandardScaler().fit(LA)
    parts = lambda L, rows_df, rows_idx: [sparse.csr_matrix(sc.transform(L)), OH.transform(rows_df[CAT_STR].astype(str))] + ([KX[rows_idx]] if glm == "ohk" else [])
    MA = sparse.hstack(parts(LA, tr.iloc[a], a)).tocsr(); MB = sparse.hstack(parts(LB, tr.iloc[b], b)).tocsr()
    MT = sparse.hstack(parts(LT, te, np.arange(n, n + len(te)))).tocsr()
    m = LogisticRegression(C=C, max_iter=5000, tol=1e-6).fit(MA, y[a])
    return m.decision_function(MA), m.decision_function(MB), m.decision_function(MT)

sig = lambda z: 1 / (1 + np.exp(-z))
oof = np.zeros(n); pt = np.zeros(len(te)); t0 = time.time()
for f, (a, b) in enumerate(folds(y)):
    A, B, T = load_fold(f)
    za = zb = zt = None
    if kind == "glm" or not plain: za, zb, zt = glm_fit(A, B, T, a, b)
    if kind == "glm":
        oof[b] = sig(zb); pt += sig(zt) / 5
        print(f"{tag} fold {f}: {roc_auc_score(y[b], oof[b]):.5f} ({time.time()-t0:.0f}s)", flush=True); continue
    Xa = pd.concat([tr.iloc[a][RAW].reset_index(drop=True), A], axis=1); Xb = pd.concat([tr.iloc[b][RAW].reset_index(drop=True), B], axis=1)
    Xt = pd.concat([te[RAW].reset_index(drop=True), T], axis=1)
    ia, ie = train_test_split(np.arange(len(a)), test_size=0.1, stratify=y[a], random_state=seed * 10 + f)
    off = lambda z, idx: None if z is None else z[idx]
    if kind == "lgb":
        import lightgbm as lgb
        m = lgb.LGBMClassifier(objective="binary", learning_rate=lr, num_leaves=leaves, min_child_samples=100, subsample=0.8, subsample_freq=1,
                               colsample_bytree=0.5, reg_lambda=1.0, n_estimators=30000, verbose=-1, n_jobs=-1, random_state=seed)
        m.fit(Xa.iloc[ia], y[a][ia], init_score=off(za, ia), eval_set=[(Xa.iloc[ie], y[a][ie])],
              eval_init_score=None if za is None else [za[ie]], eval_metric="auc", callbacks=[lgb.early_stopping(300, verbose=False)])
        rb, rt, it = m.predict(Xb, raw_score=True), m.predict(Xt, raw_score=True), m.best_iteration_
    elif kind == "xgb":
        import xgboost as xgb
        m = xgb.XGBClassifier(n_estimators=30000, learning_rate=lr, max_depth=2, subsample=0.8, colsample_bytree=0.5, min_child_weight=5,
                              reg_lambda=1.0, tree_method="hist", enable_categorical=True, max_cat_to_onehot=1, eval_metric="auc",
                              early_stopping_rounds=300, n_jobs=-1, random_state=seed, base_score=0.5)
        m.fit(Xa.iloc[ia], y[a][ia], base_margin=off(za, ia), eval_set=[(Xa.iloc[ie], y[a][ie])],
              base_margin_eval_set=None if za is None else [za[ie]], verbose=False)
        rb = m.predict(Xb, output_margin=True, base_margin=zb, iteration_range=(0, m.best_iteration + 1))
        rt = m.predict(Xt, output_margin=True, base_margin=zt, iteration_range=(0, m.best_iteration + 1)); it = m.best_iteration
        za = zb = zt = None if plain else None  # margin already included
    else:
        from catboost import CatBoostClassifier, Pool
        P = lambda X, yy, z: Pool(X, yy, cat_features=CAT_STR, baseline=z)
        m = CatBoostClassifier(iterations=30000, learning_rate=lr, depth=3, l2_leaf_reg=3, od_type="Iter", od_wait=300, eval_metric="AUC",
                               thread_count=-1, verbose=0, random_seed=seed)
        m.fit(P(Xa.iloc[ia], y[a][ia], off(za, ia)), eval_set=P(Xa.iloc[ie], y[a][ie], off(za, ie)), use_best_model=True)
        rb, rt, it = m.predict(Xb, prediction_type="RawFormulaVal"), m.predict(Xt, prediction_type="RawFormulaVal"), m.get_best_iteration()
    if kind in ("lgb", "cat") and za is not None: rb, rt = rb + zb, rt + zt
    oof[b] = sig(rb); pt += sig(rt) / 5
    print(f"{tag} fold {f}: {roc_auc_score(y[b], oof[b]):.5f} iters {it} ({time.time()-t0:.0f}s)", flush=True)
fa = [roc_auc_score(y[b], oof[b]) for _, b in folds(y)]
print(f"{tag} CV AUC {roc_auc_score(y, oof):.5f}  fold-mean {np.mean(fa):.5f}")
np.save(f"oof/{tag}_oof.npy", oof); np.save(f"oof/{tag}_test.npy", pt)
