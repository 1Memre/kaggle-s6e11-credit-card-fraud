"""Teacher feature (S6E10 29th-place idea): models trained ONLY on the original 20k rows score every competition row.
No competition label is used, so the feature is leak-free for the competition CV.
Teachers: LightGBM on raw columns, and a logistic GLM on per-column original fraud rates (smoothed). Saved: cache/teacher.parquet"""
import sys, numpy as np, pandas as pd, lightgbm as lgb
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score
sys.path.insert(0, "src"); from features import load, CAT_STR, BOOLS, NUMS
tr, te, y, orig = load()
yo = orig.pop("is_fraud").astype(int).values
feats = [c for c in tr.columns if c != "id"]
full = pd.concat([tr[feats], te[feats]], ignore_index=True)
O = orig[feats].copy()
for c in CAT_STR:
    cats = sorted(set(full[c]) | set(O[c])); full[c] = pd.Categorical(full[c], cats); O[c] = pd.Categorical(O[c], cats)
P = dict(objective="binary", learning_rate=0.03, num_leaves=7, min_child_samples=30, subsample=0.8, subsample_freq=1,
         colsample_bytree=0.7, reg_lambda=5.0, verbose=-1, n_jobs=4)
# pick the tree count by CV inside the original data, then fit on all 20k
oof = np.zeros(len(yo)); its = []
for a, b in StratifiedKFold(5, shuffle=True, random_state=0).split(O, yo):
    m = lgb.LGBMClassifier(n_estimators=3000, **P).fit(O.iloc[a], yo[a], eval_set=[(O.iloc[b], yo[b])], eval_metric="auc",
                                                       callbacks=[lgb.early_stopping(200, verbose=False)])
    oof[b] = m.predict_proba(O.iloc[b])[:, 1]; its.append(m.best_iteration_)
print(f"teacher LGB on original: inner CV AUC {roc_auc_score(yo, oof):.4f}, trees {int(np.mean(its))}")
tl = lgb.LGBMClassifier(n_estimators=int(np.mean(its)), **P).fit(O, yo)
t_lgb = tl.predict(full, raw_score=True)
# GLM teacher on smoothed per-value original rates (numbers binned by quantile in the original)
prior = yo.mean(); Z = []
for c in feats:
    if c in NUMS and O[c].nunique() > 30:
        qs = np.unique(np.quantile(O[c].astype(float), np.linspace(0, 1, 21))); ko = np.digitize(O[c].astype(float), qs[1:-1]); kf = np.digitize(full[c].astype(float), qs[1:-1])
    else:
        ko, kf = O[c].astype(str).values, full[c].astype(str).values
    g = pd.DataFrame({"k": ko, "y": yo}).groupby("k")["y"].agg(["sum", "count"]); r = (g["sum"] + 20 * prior) / (g["count"] + 20)
    Z.append((pd.Series(ko).map(r).fillna(prior).values, pd.Series(kf).map(r).fillna(prior).values))
lg_ = lambda p: np.log(p / (1 - p))
Xo = np.column_stack([lg_(z[0]) for z in Z]); Xf = np.column_stack([lg_(z[1]) for z in Z])
glm = LogisticRegression(C=0.3, max_iter=3000).fit(Xo, yo); t_glm = glm.decision_function(Xf)
n = len(tr)
print(f"teacher AUC on competition train (no fitting on it): LGB {roc_auc_score(y, t_lgb[:n]):.4f} | GLM {roc_auc_score(y, t_glm[:n]):.4f}")
pd.DataFrame({"teacher_lgb": t_lgb.astype(np.float32), "teacher_glm": t_glm.astype(np.float32)}).to_parquet("cache/teacher.parquet")
print("saved cache/teacher.parquet")
