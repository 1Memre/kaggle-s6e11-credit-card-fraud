"""Feature ablation with LightGBM (faster lr for comparison). Usage: python src/exp_lgb.py VARIANT [VARIANT...]"""
import sys, time, itertools, numpy as np, pandas as pd, lightgbm as lgb
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score
sys.path.insert(0, "src"); from features import *

TE_COLS = ["auth_method", "merchant_category", "channel", "device_type", "card_type",
           "cvv_retry_count", "is_new_merchant", "ip_country_mismatch", "prior_disputes", "txn_count_last_24h"]
PAIRS = list(itertools.combinations(TE_COLS, 2))

def build(variant, tr, te):
    feats_extra = []
    if "basic" in variant: tr, te = add_basic(tr), add_basic(te)
    if "freq" in variant: tr, te = add_freq(tr, te, ["amount_usd", "account_balance_usd", "velocity_score",
                                                    "merchant_risk_score", "hours_since_last_txn", "distance_from_home_km"])
    catcols = list(CAT_STR)
    if "numcat" in variant:  # low-card numerics also as categorical copies
        for c in ["txn_count_last_24h", "card_age_months", "customer_age", "time_of_day_hour", "cvv_retry_count", "prior_disputes"]:
            tr[c + "_c"] = tr[c]; te[c + "_c"] = te[c]; catcols.append(c + "_c")
    if "te" in variant:
        for a, b in PAIRS:
            n = f"{a}__{b}"; tr[n] = combo(tr, [a, b]); te[n] = combo(te, [a, b]); feats_extra.append(n)
    tr, te = to_category(tr, te, catcols)
    return tr, te, feats_extra

def run(variant, lr=0.06, save=None, params_over=None):
    tr, te, y, _ = load()
    tr, te, te_keys = build(variant, tr, te)
    base = [c for c in tr.columns if c != "id" and c not in te_keys]
    params = dict(objective="binary", learning_rate=lr, num_leaves=63, min_child_samples=100,
                  subsample=0.8, subsample_freq=1, colsample_bytree=0.6, reg_lambda=1.0,
                  n_estimators=10000, verbose=-1, n_jobs=-1)
    if params_over: params.update(params_over)
    oof = np.zeros(len(tr)); pt = np.zeros(len(te)); t0 = time.time()
    for f, (a, b) in enumerate(folds(y)):
        Xa, Xb, Xt = tr.iloc[a][base].copy(), tr.iloc[b][base].copy(), te[base].copy()
        if te_keys:
            prior = y[a].mean()
            inner = StratifiedKFold(5, shuffle=True, random_state=SEED + f).split(np.zeros(len(a)), y[a])
            inner = list(inner)
            for k in te_keys:
                col_a = tr[k].iloc[a]
                enc_a = np.zeros(len(a))
                for ia, ib in inner:
                    enc_a[ib] = te_fold(col_a.iloc[ia], y[a][ia], col_a.iloc[ib], prior=prior)
                Xa[k + "_te"] = enc_a
                Xb[k + "_te"] = te_fold(col_a, y[a], tr[k].iloc[b], prior=prior)
                Xt[k + "_te"] = te_fold(col_a, y[a], te[k], prior=prior)
        m = lgb.LGBMClassifier(**params)
        m.fit(Xa, y[a], eval_set=[(Xb, y[b])], eval_metric="auc", callbacks=[lgb.early_stopping(200, verbose=False)])
        oof[b] = m.predict_proba(Xb)[:, 1]; pt += m.predict_proba(Xt)[:, 1] / 5
    auc = roc_auc_score(y, oof)
    print(f"[{variant}] CV AUC {auc:.5f}  nfeat {Xa.shape[1]}  ({time.time()-t0:.0f}s)", flush=True)
    if save:
        np.save(f"oof/{save}_oof.npy", oof); np.save(f"oof/{save}_test.npy", pt)
        pd.DataFrame({"id": te["id"], "is_fraud": pt}).to_csv(f"subs/{save}.csv", index=False)
    return auc

if __name__ == "__main__":
    import warnings; warnings.filterwarnings("ignore")
    for v in sys.argv[1:]: run(v)
