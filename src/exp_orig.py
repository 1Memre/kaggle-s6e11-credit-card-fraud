"""Test ways of using the original dataset (LightGBM, lr=0.06, same folds). Usage: python src/exp_orig.py VARIANT..."""
import sys, time, warnings, numpy as np, pandas as pd, lightgbm as lgb
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score
sys.path.insert(0, "src"); from features import *
warnings.filterwarnings("ignore")
OTE_COLS = [c for c in NUMS + CAT_STR + BOOLS]
LOW = [c for c in NUMS + CAT_STR + BOOLS if c not in ("amount_usd","hours_since_last_txn","distance_from_home_km","account_balance_usd","velocity_score","merchant_risk_score")]

def prepare(variant):
    tr, te, y, orig = load()
    o = orig.copy()
    if "ote" in variant:
        cols = LOW if "low" in variant else OTE_COLS
        tr, te = add_orig_te(tr, te, o, cols)
        # out-of-fold encoding for the orig rows themselves (avoid self-label leakage)
        parts = []
        for ia, ib in StratifiedKFold(5, shuffle=True, random_state=SEED).split(o, o.is_fraud):
            _, ob = add_orig_te(o.iloc[ib].drop(columns="is_fraud"), o.iloc[ib].drop(columns="is_fraud"), o.iloc[ia], cols)
            parts.append(ob)
        o = pd.concat(parts).loc[o.index].assign(is_fraud=o.is_fraud)
    tr, te = add_basic(tr), add_basic(te)
    Xo, yo = split_orig(add_basic(o))
    allc = pd.concat([tr, te, Xo])
    for c in CAT_STR:
        dt = pd.CategoricalDtype(sorted(allc[c].astype(str).unique()))
        for d in (tr, te, Xo): d[c] = d[c].astype(str).astype(dt)
    return tr, te, y, Xo, yo

def run(variant, lr=0.06, w_orig=1.0):
    tr, te, y, Xo, yo = prepare(variant)
    feats = [c for c in tr.columns if c != "id"]
    oof = np.zeros(len(tr)); t0 = time.time()
    for f, (a, b) in enumerate(folds(y)):
        Xa, ya = tr.iloc[a][feats], y[a]; wa = np.ones(len(a))
        if "rows" in variant:
            Xa = pd.concat([Xa, Xo[feats]]); ya = np.concatenate([ya, yo]); wa = np.concatenate([wa, np.full(len(yo), w_orig)])
        m = lgb.LGBMClassifier(objective="binary", learning_rate=lr, num_leaves=63, min_child_samples=100,
                               subsample=0.8, subsample_freq=1, colsample_bytree=0.6, reg_lambda=1.0,
                               n_estimators=10000, verbose=-1, n_jobs=-1)
        m.fit(Xa, ya, sample_weight=wa, eval_set=[(tr.iloc[b][feats], y[b])], eval_metric="auc",
              callbacks=[lgb.early_stopping(200, verbose=False)])
        oof[b] = m.predict_proba(tr.iloc[b][feats])[:, 1]
    print(f"[{variant} w={w_orig}] CV AUC {roc_auc_score(y, oof):.5f} nfeat {len(feats)} ({time.time()-t0:.0f}s)", flush=True)

if __name__ == "__main__":
    for v in sys.argv[1:]:
        name, _, w = v.partition("@"); run(name, w_orig=float(w or 1))
