"""30 Nov: ahmednourallah v7 (LB 0.95819) recipe replicated: <=-only quantile predicates (13 num x 11 q ~142), pair cells, >=750 rows (scaled to 4 folds: 600) & 0 frauds.
Nested (search on 4 folds, park in 5th) on v76a OOF; also full-train cell list for test side."""
import numpy as np, pandas as pd, itertools
from sklearn.metrics import roc_auc_score
exec(open("src/cmp_73_74.py").read().split("S = lgr(")[0])
SA = lgr(np.load("oof/stack_combo_all_oof.npy"))
v76 = zf(rec(.85 * lgr(.4 * SA + .1 * C["sam2"] + .5 * C["gcv"]) + .15 * C["wall"]))
base = fm(v76); print("v76a CV", base.mean(), flush=True)
tr = pd.read_csv("data/train.csv"); te = pd.read_csv("data/test.csv")
num = ["amount_usd","hours_since_last_txn","txn_count_last_24h","distance_from_home_km","card_age_months","customer_age","account_balance_usd",
       "cvv_retry_count","velocity_score","merchant_risk_score","prior_disputes","time_of_day_hour","day_of_week"]
QL = [.005,.01,.02,.03,.05,.075,.1,.15,.2,.25,.3]
P = []; PT = []; names = []
for c in num:
    v = tr[c].values.astype(float); vt = te[c].values.astype(float); seen = set()
    for q in QL:
        t = np.quantile(v, q)
        if t in seen or (v <= t).mean() >= .5: continue
        seen.add(t); P.append(v <= t); PT.append(vt <= t); names.append(f"{c}<={t:g}")
P = np.array(P); PT = np.array(PT); print("predicates", len(P), flush=True)
pairs = [(i, j) for i, j in itertools.combinations(range(len(P)), 2) if names[i].split("<=")[0] != names[j].split("<=")[0]]
print("pairs", len(pairs), flush=True)
ya = y.astype(bool)
for minrows, tag in [(600, "750/0.8"), (750, "750"), (1200, "1500/0.8")]:
    out = []; tn = 0; tf = 0
    for k, (a, b) in enumerate(F):
        ina = np.zeros(n, bool); ina[a] = True; park = np.zeros(n, bool)
        for i, j in pairs:
            m = P[i] & P[j]
            if (m & ina).sum() >= minrows and not (m & ina & ya).any(): park |= m
        park &= ~ze; nb = park.copy(); nb[a] = False
        s = v76.copy(); s[park] = s[~(ze | park)].min() - 5 + rankdata(s[park]) / max(park.sum(), 1)
        out.append(roc_auc_score(y[b], s[b]) - base[k]); tn += nb.sum(); tf += y[nb].sum()
    out = np.array(out) * 1e5
    print(f"minrows {minrows} ({tag}): nested {out.mean():+.2f} ({(out>0).sum()}/5) {np.round(out,1)} held-out new parked {tn} frauds {tf}", flush=True)
# full-train cells (for test side)
park = np.zeros(n, bool); parkt = np.zeros(len(te), bool); kept = 0
for i, j in pairs:
    m = P[i] & P[j]
    if m.sum() >= 750 and not (m & ya).any(): park |= m; parkt |= PT[i] & PT[j]; kept += 1
print("FULL cells kept", kept, "train rows", park.sum(), "frauds", y[park].sum(), "test rows", parkt.sum(), flush=True)
np.save("cache/cells750_test_mask.npy", parkt)
