"""A/B test: does the ORIGINAL 20k dataset help when used as extra training rows (not only as features)?
Same model in every arm: plain LightGBM (4 leaves) on raw columns + out-of-fold digit target encodings (te3 keys).
Arms per outer fold (scored only on competition validation rows, so all arms are comparable):
  base   : TE statistics and training rows from the competition fold-train part only
  te     : TE statistics also count the 20k original rows; training rows = competition only
  te+rows: TE statistics with original rows AND the 20k original rows appended to the training set (weight W)
Usage: python src/orig_aug.py [folds=0,1] [W=1.0] [lr=0.1]"""
import sys, time, numpy as np, pandas as pd, lightgbm as lgb
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.metrics import roc_auc_score
sys.path.insert(0, "src"); from features import *; from te2 import enc; from te3 import build_keys3
opt = dict(a.split("=") for a in sys.argv[1:] if "=" in a)
FOLDS = [int(x) for x in opt.get("folds", "0,1").split(",")]; W = float(opt.get("W", 1.0)); LR = float(opt.get("lr", 0.1))
tr, te, y, orig = load(); n, nt = len(tr), len(te)
yo = orig.pop("is_fraud").astype(int).values; no = len(orig)
cols = [c for c in tr.columns if c != "id"]
full = pd.concat([tr[cols], te[cols], orig[cols]], ignore_index=True)
K = build_keys3(full); names = list(K); print(len(names), "keys;", no, "original rows, fraud rate", yo.mean().round(4), flush=True)
RAW = full[NUMS + BOOLS].astype(float).copy()
for c in CAT_STR: RAW[c] = pd.Categorical(full[c]).codes
itr, iorig = np.arange(n), np.arange(n + nt, n + nt + no)

def te_block(fit_idx, fit_y, rows_idx, inner_rows_pos=None, prior=None, smooth=100):
    """Encodings for rows_idx from (fit_idx, fit_y). If inner_rows_pos is given, rows_idx are part of the fit set and get inner-OOF values."""
    M = np.zeros((len(rows_idx), len(names)), np.float32)
    for j, nm in enumerate(names):
        k = K[nm]
        if inner_rows_pos is None: M[:, j] = enc(k[fit_idx], fit_y, k[rows_idx], prior, smooth)
        else:
            for keep, out in inner_rows_pos:   # positions inside fit_idx: fit on keep, encode out
                M[out, j] = enc(k[fit_idx[keep]], fit_y[keep], k[fit_idx[out]], prior, smooth)
    return M

def run(f, arm):
    a, b = folds(y)[f]; t0 = time.time()
    use_orig = arm != "base"
    fit_idx = np.concatenate([itr[a], iorig]) if use_orig else itr[a]
    fit_y = np.concatenate([y[a], yo]) if use_orig else y[a]
    prior = y[a].mean()
    inner = list(StratifiedKFold(5, shuffle=True, random_state=SEED + 10 + f).split(np.zeros(len(fit_idx)), fit_y))
    A = te_block(fit_idx, fit_y, fit_idx, inner, prior)          # inner-OOF for every fit row (competition + original)
    B = te_block(fit_idx, fit_y, itr[b], None, prior)
    XA = np.hstack([RAW.values[fit_idx], A]); XB = np.hstack([RAW.values[itr[b]], B])
    n_comp = len(a)
    train_rows = np.arange(len(fit_idx)) if arm == "te+rows" else np.arange(n_comp)
    comp_tr, comp_es = train_test_split(np.arange(n_comp), test_size=0.1, stratify=y[a], random_state=f)
    fit_rows = np.setdiff1d(train_rows, comp_es)                  # early-stopping rows are competition rows only
    w = np.where(fit_rows >= n_comp, W, 1.0)
    m = lgb.LGBMClassifier(objective="binary", learning_rate=LR, num_leaves=4, min_child_samples=100, subsample=0.8, subsample_freq=1,
                           colsample_bytree=0.5, reg_lambda=1.0, n_estimators=20000, verbose=-1, n_jobs=4, random_state=0)
    m.fit(XA[fit_rows], fit_y[fit_rows], sample_weight=w, eval_set=[(XA[comp_es], fit_y[comp_es])], eval_metric="auc",
          callbacks=[lgb.early_stopping(200, verbose=False)])
    auc = roc_auc_score(y[b], m.predict(XB, raw_score=True))
    print(f"fold {f} {arm:8s} AUC {auc:.5f} iters {m.best_iteration_} ({time.time()-t0:.0f}s)", flush=True)
    return auc

res = {arm: [run(f, arm) for f in FOLDS] for arm in ["base", "te", "te+rows"]}
for arm, v in res.items(): print(f"{arm:8s} mean {np.mean(v):.5f}  vs base {np.mean(v) - np.mean(res['base']):+.5f}  per-fold {np.round(v, 5).tolist()}")
