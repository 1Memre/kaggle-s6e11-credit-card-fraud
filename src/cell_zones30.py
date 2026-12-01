"""30 Nov: ahmednourallah 'Verified Zero-Fraud Regions' idea, tested NESTED on v76a OOF.
Pair cells (AND of two 1-sided quantile predicates), >=minrows train rows & 0 frauds found on 4 folds -> park those rows of 5th fold at bottom."""
import numpy as np, pandas as pd, itertools
exec(open("src/cmp_73_74.py").read().split("S = lgr(")[0])
SA = lgr(np.load("oof/stack_combo_all_oof.npy"))
v76 = zf(rec(.85 * lgr(.4 * SA + .1 * C["sam2"] + .5 * C["gcv"]) + .15 * C["wall"]))
base = fm(v76); print("v76a CV", base.mean(), flush=True)
tr = pd.read_csv("data/train.csv")
num = ["amount_usd","hours_since_last_txn","txn_count_last_24h","distance_from_home_km","card_age_months","customer_age","account_balance_usd",
       "cvv_retry_count","velocity_score","merchant_risk_score","prior_disputes","time_of_day_hour","day_of_week"]
P = []; names = []
for c in num:
    v = tr[c].values.astype(float)
    for q in [.005,.01,.02,.05,.1,.2]:
        t = np.quantile(v, q); m = v <= t
        if 0 < m.mean() < .5 and (c, "<=", t) not in names: P.append(m); names.append((c, "<=", t))
        t = np.quantile(v, 1-q); m = v >= t
        if 0 < m.mean() < .5 and (c, ">=", t) not in names: P.append(m); names.append((c, ">=", t))
for c in ["is_foreign_transaction","is_new_merchant","used_vpn","ip_country_mismatch","billing_shipping_mismatch","is_ai_generated_scam_attempt"]:
    v = tr[c].astype(str).values == "False"; P.append(v); names.append((c, "==", "False"))
P = np.array(P); print("predicates", len(P), flush=True)
pairs = [(i, j) for i, j in itertools.combinations(range(len(P)), 2) if names[i][0] != names[j][0]]
for minrows in [600, 1200, 2400]:
    out = []; tot_new = 0; tot_fr = 0
    for k, (a, b) in enumerate(F):
        ina = np.zeros(n, bool); ina[a] = True; ya = y.astype(bool)
        park = np.zeros(n, bool)
        for i, j in pairs:
            m = P[i] & P[j]
            if (m & ina).sum() >= minrows and not (m & ina & ya).any(): park |= m
        park &= ~ze
        newb = park.copy(); newb[a] = False
        s = v76.copy(); lo = s[~(ze | park)].min()
        s[park] = lo - 5 + rankdata(s[park]) / park.sum()
        from sklearn.metrics import roc_auc_score
        auc = roc_auc_score(y[b], s[b]); out.append(auc - base[k]); tot_new += newb.sum(); tot_fr += y[newb].sum()
    out = np.array(out) * 1e5
    print(f"minrows {minrows}: nested delta {out.mean():+.2f}e-5 ({(out>0).sum()}/5) {np.round(out,1)}  held-out parked rows {tot_new} frauds {tot_fr}", flush=True)
