"""30 Nov out-of-box: PAIR exact-value key target encoding (honest: TE from other folds) as residual correction on v76a OOF, nested beta."""
import numpy as np, pandas as pd, itertools
from sklearn.metrics import roc_auc_score
from scipy.special import logit
exec(open("src/cmp_73_74.py").read().split("S = lgr(")[0])
SA = lgr(np.load("oof/stack_combo_all_oof.npy"))
v76 = zf(rec(.85 * lgr(.4 * SA + .1 * C["sam2"] + .5 * C["gcv"]) + .15 * C["wall"]))
base = fm(v76); print("v76a CV", base.mean(), flush=True)
num = ["amount_usd","hours_since_last_txn","txn_count_last_24h","distance_from_home_km","card_age_months","customer_age","account_balance_usd",
       "cvv_retry_count","velocity_score","merchant_risk_score","prior_disputes","time_of_day_hour","day_of_week"]
codes = {c: pd.factorize(raw[c].values)[0] for c in num}
pr = y.mean(); m = 20
res = []
for c1, c2 in itertools.combinations(num, 2):
    g = pd.factorize(codes[c1].astype(np.int64) * 10**7 + codes[c2])[0]
    sz = np.bincount(g)
    if np.median(sz[g]) > 2000 or (sz[g] > 1).mean() < .05: continue
    feat = np.zeros(n)
    for k, (a, b) in enumerate(F):
        cnt = np.bincount(g[a], minlength=g.max()+1); fr = np.bincount(g[a], weights=y[a], minlength=g.max()+1)
        te = (fr + pr * m) / (cnt + m); feat[b] = logit(te[g[b]]) - logit(pr)
    # nested beta: grid on 4 folds, apply 5th
    grid = [-.5,-.25,-.1,0,.1,.25,.5,1]
    d = []
    for k in range(5):
        tr_auc = []
        for bt in grid:
            s = v76 + bt * feat; tr_auc.append(np.mean([roc_auc_score(y[F[j][1]], s[F[j][1]]) for j in range(5) if j != k]))
        bt = grid[int(np.argmax(tr_auc))]; s = v76 + bt * feat; d.append(roc_auc_score(y[F[k][1]], s[F[k][1]]) - base[k])
    d = np.array(d) * 1e5
    print(f"{c1}&{c2}: grp>1 {(sz[g]>1).mean():.2f} med {np.median(sz[g]):.0f}  nested {d.mean():+.2f} ({(d>0).sum()}/5) {np.round(d,1)}", flush=True)
