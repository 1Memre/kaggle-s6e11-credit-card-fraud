"""30 Nov out-of-box: prediction smoothing on PAIR exact-value keys (label-free, same-fold groups), on top of v76a OOF; nested lambda."""
import numpy as np, pandas as pd, itertools
from sklearn.metrics import roc_auc_score
exec(open("src/cmp_73_74.py").read().split("S = lgr(")[0])
SA = lgr(np.load("oof/stack_combo_all_oof.npy"))
pre = rec(.85 * lgr(.4 * SA + .1 * C["sam2"] + .5 * C["gcv"]) + .15 * C["wall"])
v76 = zf(pre); base = fm(v76); print("v76a CV", base.mean(), flush=True)
cols = ["amount_usd","hours_since_last_txn","txn_count_last_24h","distance_from_home_km","card_age_months","customer_age","account_balance_usd",
       "cvv_retry_count","velocity_score","merchant_risk_score","prior_disputes","time_of_day_hour","day_of_week","merchant_category","channel","device_type","card_type","auth_method"]
grid = [0, .05, .1, .2, .3]
for c1, c2 in itertools.combinations(cols, 2):
    kv = (raw[c1].astype(str) + "|" + raw[c2].astype(str)).values
    g = pd.factorize(pd.Series(kv) + "#" + pd.Series(fold).astype(str))[0]; cnt = np.bincount(g)
    if (cnt[g] > 1).mean() < .05 or np.median(cnt[g]) > 3000: continue
    A = np.array([fm(zf(smooth(pre, kv, l))) for l in grid])  # 5 x 5
    d = []
    for k in range(5):
        o = [j for j in range(5) if j != k]; li = int(np.argmax(A[:, o].mean(1))); d.append(A[li, k] - base[k])
    d = np.array(d) * 1e5
    print(f"{c1}&{c2}: grp>1 {(cnt[g]>1).mean():.2f} med {np.median(cnt[g]):.0f} best-l {grid[int(np.argmax(A.mean(1)))]} in {(A.mean(1).max()-base.mean())*1e5:+.2f} nested {d.mean():+.2f} ({(d>0).sum()}/5)", flush=True)
