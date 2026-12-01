"""Baseline: LightGBM, 5-fold StratifiedKFold (fixed seed=42). Saves OOF + test preds."""
import numpy as np, pandas as pd, lightgbm as lgb, time
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score

tr = pd.read_csv("data/train.csv"); te = pd.read_csv("data/test.csv")
y = tr.pop("is_fraud").astype(int).values
feats = [c for c in tr.columns if c != "id"]
cats = [c for c in feats if not pd.api.types.is_numeric_dtype(tr[c]) and not pd.api.types.is_bool_dtype(tr[c])]
for c in cats:
    allv = pd.concat([tr[c], te[c]]).astype(str)
    dt = pd.CategoricalDtype(sorted(allv.unique()))
    tr[c] = tr[c].astype(str).astype(dt); te[c] = te[c].astype(str).astype(dt)
for c in feats:
    if pd.api.types.is_bool_dtype(tr[c]): tr[c] = tr[c].astype(int); te[c] = te[c].astype(int)
X, Xt = tr[feats], te[feats]

params = dict(objective="binary", learning_rate=0.03, num_leaves=63, min_child_samples=100,
              subsample=0.8, subsample_freq=1, colsample_bytree=0.6, reg_lambda=1.0,
              n_estimators=5000, verbose=-1, n_jobs=-1)
skf = StratifiedKFold(5, shuffle=True, random_state=42)
oof = np.zeros(len(X)); pt = np.zeros(len(Xt)); t0 = time.time()
for f, (a, b) in enumerate(skf.split(X, y)):
    m = lgb.LGBMClassifier(**params)
    m.fit(X.iloc[a], y[a], eval_set=[(X.iloc[b], y[b])], eval_metric="auc",
          callbacks=[lgb.early_stopping(200, verbose=False)])
    oof[b] = m.predict_proba(X.iloc[b])[:, 1]; pt += m.predict_proba(Xt)[:, 1] / 5
    print(f"fold {f}: AUC {roc_auc_score(y[b], oof[b]):.5f}  iters {m.best_iteration_}  ({time.time()-t0:.0f}s)", flush=True)
print(f"CV AUC: {roc_auc_score(y, oof):.5f}")
imp = pd.Series(m.booster_.feature_importance("gain"), index=feats).sort_values(ascending=False)
print("top features (gain):"); print((imp/imp.sum()).round(3).head(15).to_string())
np.save("oof/lgb_base_oof.npy", oof); np.save("oof/lgb_base_test.npy", pt)
pd.DataFrame({"id": te["id"], "is_fraud": pt}).to_csv("subs/lgb_base.csv", index=False)
