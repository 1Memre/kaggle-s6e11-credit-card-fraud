"""Final-ish GBDT models on 'basic' features, same folds. Usage: python src/train_gbdt.py lgb|xgb|cat"""
import sys, time, warnings, numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score
sys.path.insert(0, "src"); from features import *
warnings.filterwarnings("ignore")
which = sys.argv[1]
use_dte = "--dte" in sys.argv
if use_dte:
    from digit_te import load_fold
SEEDARG = [int(a.split("=")[1]) for a in sys.argv if a.startswith("--seed=")]
mseed = SEEDARG[0] if SEEDARG else None
tag = which + ("_dte" if use_dte else "") + (f"_s{mseed}" if mseed is not None else "")
tr, te, y, _ = load()
tr, te = add_basic(tr), add_basic(te)
feats = [c for c in tr.columns if c != "id"]
oof = np.zeros(len(tr)); pt = np.zeros(len(te)); t0 = time.time()

if which in ("lgb", "xgb"):
    tr, te = to_category(tr, te, CAT_STR)
for f, (a, b) in enumerate(folds(y)):
    Xa, Xb, Xt = tr.iloc[a][feats], tr.iloc[b][feats], te[feats]
    if use_dte:
        A, B, T = load_fold(f)
        Xa = pd.concat([Xa.reset_index(drop=True), A], axis=1); Xb = pd.concat([Xb.reset_index(drop=True), B], axis=1)
        Xt = pd.concat([Xt.reset_index(drop=True), T], axis=1)
    if which == "lgb":
        import lightgbm as lgb
        m = lgb.LGBMClassifier(objective="binary", learning_rate=0.02, num_leaves=31, min_child_samples=200,
                               subsample=0.8, subsample_freq=1, colsample_bytree=0.5, reg_lambda=5.0,
                               cat_smooth=50, n_estimators=20000, verbose=-1, n_jobs=-1, random_state=mseed)
        m.fit(Xa, y[a], eval_set=[(Xb, y[b])], eval_metric="auc", callbacks=[lgb.early_stopping(300, verbose=False)])
        pb, ptf, it = m.predict_proba(Xb)[:, 1], m.predict_proba(Xt)[:, 1], m.best_iteration_
    elif which == "xgb":
        import xgboost as xgb
        m = xgb.XGBClassifier(n_estimators=20000, learning_rate=0.02, max_depth=6, min_child_weight=5,
                              subsample=0.8, colsample_bytree=0.5, reg_lambda=5.0, tree_method="hist",
                              enable_categorical=True, max_cat_to_onehot=1, eval_metric="auc",
                              early_stopping_rounds=300, n_jobs=-1, random_state=mseed or 0)
        m.fit(Xa, y[a], eval_set=[(Xb, y[b])], verbose=False)
        pb, ptf, it = m.predict_proba(Xb)[:, 1], m.predict_proba(Xt)[:, 1], m.best_iteration
    else:
        from catboost import CatBoostClassifier
        m = CatBoostClassifier(iterations=20000, learning_rate=0.05, depth=6, l2_leaf_reg=5,
                               eval_metric="AUC", od_type="Iter", od_wait=300, cat_features=CAT_STR,
                               thread_count=-1, verbose=0, random_seed=SEED if mseed is None else mseed)
        m.fit(Xa, y[a], eval_set=(Xb, y[b]), use_best_model=True)
        pb, ptf, it = m.predict_proba(Xb)[:, 1], m.predict_proba(Xt)[:, 1], m.get_best_iteration()
    oof[b] = pb; pt += ptf / 5
    print(f"{which} fold {f}: AUC {roc_auc_score(y[b], pb):.5f} iters {it} ({time.time()-t0:.0f}s)", flush=True)
print(f"{tag} CV AUC: {roc_auc_score(y, oof):.5f}")
np.save(f"oof/{tag}_oof.npy", oof); np.save(f"oof/{tag}_test.npy", pt)
pd.DataFrame({"id": te["id"], "is_fraud": pt}).to_csv(f"subs/{tag}.csv", index=False)
