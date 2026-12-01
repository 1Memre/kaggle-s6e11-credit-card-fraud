"""A/B for label-free auxiliary residual features (cache/aux_feats.parquet from src/aux_feats.py). Copied harness from pair_te.py.
Original note: exact-value PAIRS of float columns. Rows whose (a, b) exact pair also appears in other rows have a very different fraud
rate (e.g. velocity+risk: 1.4% shared vs 5.7% unique) -> joint 'density' of the generator output. Our te3 keys hold single exact values
and only binned pairs. Arms: base | +pairTE (15 exact pairs) | +pairTE+pairCNT (label-free counts over train+test).
Same harness as tok_te.py. Usage: python src/pair_te.py [folds=0,1,2,3,4] [--save]"""
import sys, time, itertools, numpy as np, pandas as pd, lightgbm as lgb
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.metrics import roc_auc_score
sys.path.insert(0, "src"); from features import *; from te2 import enc, FLOATS; from te3 import build_keys3
opt = dict(a.split("=") for a in sys.argv[1:] if "=" in a)
FOLDS = [int(x) for x in opt.get("folds", "0,1,2,3,4").split(",")]; LR = float(opt.get("lr", 0.1))
tr, te, y, _ = load(); n, nt = len(tr), len(te)
cols = [c for c in tr.columns if c != "id"]
full = pd.concat([tr[cols], te[cols]], ignore_index=True)
K = build_keys3(full); base_names = list(K)
ex = {c: np.rint(full[c].values * 100).astype(np.int64) for c in FLOATS}
CNT = {}
for a_, b_ in itertools.combinations(FLOATS, 2):
    k = pd.factorize(pd.Series(ex[a_] * 10**9 + ex[b_]))[0].astype(np.int64); nm = f"p_{a_[:8]}_{b_[:8]}"
    K[nm] = k; CNT[nm] = np.bincount(k)[k].astype(np.float32)
tok_names = [k for k in K if k.startswith("p_")]
RAW = full[NUMS + BOOLS].astype(float).copy()
for c in CAT_STR: RAW[c] = pd.Categorical(full[c]).codes
CNTM = pd.read_parquet("cache/aux_feats.parquet").values.astype(np.float32)

def te_mat(names, fit_idx, fit_y, rows_idx, inner, prior, smooth=100):
    M = np.zeros((len(rows_idx), len(names)), np.float32)
    for j, nm in enumerate(names):
        k = K[nm]
        if inner is None: M[:, j] = enc(k[fit_idx], fit_y, k[rows_idx], prior, smooth)
        else:
            for keep, out in inner: M[out, j] = enc(k[fit_idx[keep]], fit_y[keep], k[fit_idx[out]], prior, smooth)
    return M

def run(f, names, cnt=False):
    a, b = folds(y)[f]; t0 = time.time(); prior = y[a].mean()
    inner = list(StratifiedKFold(5, shuffle=True, random_state=SEED + 10 + f).split(np.zeros(len(a)), y[a]))
    XA = np.hstack([RAW.values[a], te_mat(names, a, y[a], a, inner, prior)] + ([CNTM[a]] if cnt else []))
    XB = np.hstack([RAW.values[b], te_mat(names, a, y[a], b, None, prior)] + ([CNTM[b]] if cnt else []))
    XT = np.hstack([RAW.values[n:], te_mat(names, a, y[a], np.arange(n, n + nt), None, prior)] + ([CNTM[n:]] if cnt else [])) if "--save" in sys.argv else None
    i_tr, i_es = train_test_split(np.arange(len(a)), test_size=0.1, stratify=y[a], random_state=f)
    m = lgb.LGBMClassifier(objective="binary", learning_rate=LR, num_leaves=4, min_child_samples=100, subsample=0.8, subsample_freq=1,
                           colsample_bytree=0.5, reg_lambda=1.0, n_estimators=20000, verbose=-1, n_jobs=4, random_state=0)
    m.fit(XA[i_tr], y[a][i_tr], eval_set=[(XA[i_es], y[a][i_es])], eval_metric="auc", callbacks=[lgb.early_stopping(200, verbose=False)])
    pb = m.predict(XB, raw_score=True); auc = roc_auc_score(y[b], pb)
    print(f"fold {f} {len(names):3d} keys AUC {auc:.5f} iters {m.best_iteration_} ({time.time()-t0:.0f}s)", flush=True)
    return auc, pb, (m.predict(XT, raw_score=True) if XT is not None else None)

res = {}
for arm, names, cnt in [("base", base_names, False), ("+aux", base_names, True)]:
    out = [run(f, names, cnt) for f in FOLDS]; res[arm] = [o[0] for o in out]
    if "--save" in sys.argv and len(FOLDS) == 5:
        oof = np.zeros(n); pt = np.zeros(nt)
        for f, o in zip(FOLDS, out): oof[folds(y)[f][1]] = o[1]; pt += o[2] / 5
        tag = "aux_lgb_" + {"base": "base", "+aux": "aux"}[arm]; np.save(f"oof/{tag}_oof.npy", oof); np.save(f"oof/{tag}_test.npy", pt)
for arm, v in res.items(): print(f"{arm:12s} mean {np.mean(v):.5f}  vs base {np.mean(v) - np.mean(res['base']):+.5f}  per-fold {np.round(v, 5).tolist()}")
