"""ALTUNOK S6E9 idea: pseudo-labelled target encoding (2nd round). Honest version for outer fold f:
round 1 = base LGBM (raw + OOF TE of te3 keys) trained on train part a -> predicts the UNLABELED pool P = val fold b + test.
round 2 = same model, but every TE statistic also counts the pool rows with their round-1 probability as a soft label
(weight w), each row's own pseudo-label excluded. Labels of b are never used before scoring b.
Usage: python src/pl_te.py [folds=0,1,2,3,4] [w=1.0]"""
import sys, time, numpy as np, pandas as pd, lightgbm as lgb
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.metrics import roc_auc_score
sys.path.insert(0, "src"); from features import *; from te3 import build_keys3
opt = dict(a.split("=") for a in sys.argv[1:] if "=" in a)
FOLDS = [int(x) for x in opt.get("folds", "0,1,2,3,4").split(",")]; WS = [float(x) for x in opt.get("w", "0.5,1.0").split(",")]
tr, te, y, _ = load(); n, nt = len(tr), len(te)
cols = [c for c in tr.columns if c != "id"]; full = pd.concat([tr[cols], te[cols]], ignore_index=True)
K = build_keys3(full); names = list(K); K = {k: pd.factorize(v)[0] for k, v in K.items()}
RAW = full[NUMS + BOOLS].astype(float).copy()
for c in CAT_STR: RAW[c] = pd.Categorical(full[c]).codes
RAW = RAW.values; SM = 100.0

def te_block(fit_idx, fit_y, rows, prior, pool_idx=None, pool_p=None, w=0.0, self_p=None):
    """TE for `rows` from labelled fit rows + (optionally) soft-labelled pool rows; self_p = rows' own pool pseudo-label to remove (or None)."""
    M = np.zeros((len(rows), len(names)), np.float32)
    for j, nm in enumerate(names):
        k = K[nm]; L = k.max() + 1
        s = np.bincount(k[fit_idx], weights=fit_y, minlength=L); c = np.bincount(k[fit_idx], minlength=L).astype(float)
        if w > 0:
            s = s + w * np.bincount(k[pool_idx], weights=pool_p, minlength=L); c = c + w * np.bincount(k[pool_idx], minlength=L)
        kr = k[rows]; sr, cr = s[kr], c[kr]
        if self_p is not None: sr = sr - w * self_p; cr = cr - w
        M[:, j] = (sr + prior * SM) / (cr + SM)
    return M

def fit_pred(XA, ya, Xs, f):
    i_tr, i_es = train_test_split(np.arange(len(ya)), test_size=0.1, stratify=ya, random_state=f)
    m = lgb.LGBMClassifier(objective="binary", learning_rate=0.1, num_leaves=4, min_child_samples=100, subsample=0.8, subsample_freq=1,
                           colsample_bytree=0.5, reg_lambda=1.0, n_estimators=20000, verbose=-1, n_jobs=4, random_state=0)
    m.fit(XA[i_tr], ya[i_tr], eval_set=[(XA[i_es], ya[i_es])], eval_metric="auc", callbacks=[lgb.early_stopping(200, verbose=False)])
    return [m.predict(X, raw_score=True) for X in Xs]

res = {"base": []} | {f"pl w{w}": [] for w in WS}
for f in FOLDS:
    a, b = folds(y)[f]; t0 = time.time(); prior = y[a].mean(); ya = y[a]
    inner = list(StratifiedKFold(5, shuffle=True, random_state=SEED + 10 + f).split(np.zeros(len(a)), ya))
    pool = np.concatenate([b, np.arange(n, n + nt)])
    XA = np.zeros((len(a), len(names)), np.float32)
    for keep, out in inner: XA[out] = te_block(a[keep], ya[keep], a[out], prior)
    XP = te_block(a, ya, pool, prior)
    rb, rp = fit_pred(np.hstack([RAW[a], XA]), ya, [np.hstack([RAW[b], XP[:len(b)]]), np.hstack([RAW[pool], XP])], f)
    res["base"].append(roc_auc_score(y[b], rb)); pp = 1 / (1 + np.exp(-rp))
    print(f"fold {f} base {res['base'][-1]:.5f} ({time.time()-t0:.0f}s)", flush=True)
    # honest pseudo-labels: raw-feature LGBM; for train rows' TE the pool labels come from a model that did NOT see those rows
    sg = lambda r: 1 / (1 + np.exp(-r))
    pp_out = sg(fit_pred(RAW[a], ya, [RAW[pool]], f)[0]); pp_in = [sg(fit_pred(RAW[a[keep]], ya[keep], [RAW[pool]], f)[0]) for keep, _ in inner]
    print(f"   pseudo-label AUC on b (raw LGBM) {roc_auc_score(y[b], pp_out[:len(b)]):.5f}", flush=True)
    for w in WS:
        XA2 = np.zeros_like(XA)
        for (keep, out), pin in zip(inner, pp_in): XA2[out] = te_block(a[keep], ya[keep], a[out], prior, pool, pin, w)
        XP2 = te_block(a, ya, pool, prior, pool, pp_out, w, self_p=pp_out)
        r2 = fit_pred(np.hstack([RAW[a], XA2]), ya, [np.hstack([RAW[b], XP2[:len(b)]])], f)[0]
        res[f"pl w{w}"].append(roc_auc_score(y[b], r2)); print(f"fold {f} pl w{w} {res[f'pl w{w}'][-1]:.5f}  diff {(res[f'pl w{w}'][-1]-res['base'][-1])*1e5:+.1f}e-5 ({time.time()-t0:.0f}s)", flush=True)
for k, v in res.items(): print(f"{k:8s} mean {np.mean(v):.5f}  vs base {(np.mean(v)-np.mean(res['base']))*1e5:+.1f}e-5")
