"""29 Nov out-of-box round on top of v68a recipe (ref): (1) blend space: probit-rank / raw-rank / logit-rank;
(2) per-group additive offsets on the final score (LR on [score, group dummies], nested on our folds);
(3) per-segment Wall weight (segment = n_flags 0/1/2+), nested."""
import numpy as np, pandas as pd
from scipy.stats import norm
from sklearn.linear_model import LogisticRegression
exec(open("src/cv_ideas29.py").read().split("K = list(C)")[0])
mixf = lambda st: .125 * st + .125 * C["sam2"] + .25 * C["g12"] + .5 * C["gcv"]
base = .7 * lgr(mixf(C["st"])) + .3 * C["wall"]; ref = fz(base); print("ref v68", ref.mean().round(6), flush=True)
rep = lambda tag, r_: print(f"{tag:40s} {r_.mean():.6f} {(r_.mean()-ref.mean())*1e5:+.2f}e-5 ({(r_>ref).sum()}/5) {np.round((r_-ref)*1e5,1)}", flush=True)
# (1) blend spaces
rk = lambda q: (rankdata(q) - .5) / len(q)
pr = lambda q: norm.ppf(rk(q))
for nm, T_ in [("probit", pr), ("rank", rk)]:
    m = .125 * T_(C["st"]) + .125 * T_(C["sam2"]) + .25 * T_(C["g12"]) + .5 * T_(C["gcv"]); rep(f"space {nm}", fz(.7 * T_(m) + .3 * T_(C["wall"])))
# median / trimmed
Z = np.column_stack([C[k] for k in ["st", "sam2", "g12", "gcv", "wall"]]); rep("median of 5", fz(np.median(Z, 1)))
# (2) group offsets
tr = pd.read_csv("data/train.csv")
nflag = (tr[B6].astype(int).sum(axis=1) + (tr.cvv_retry_count > 0) + (tr.prior_disputes > 0)).clip(0, 4).values
groups = {"merchant_category": tr.merchant_category.values, "channel": tr.channel.values, "card_type": tr.card_type.values, "auth_method": tr.auth_method.values,
          "device_type": tr.device_type.values, "nflag": nflag, "hour": tr.time_of_day_hour.values, "dow": tr.day_of_week.values}
def offs(G):
    D = pd.get_dummies(pd.DataFrame(G)).values.astype(float); X = np.column_stack([base, D]); o = np.zeros(n)
    for a, b in F: o[b] = LogisticRegression(C=1.0, max_iter=3000).fit(X[a], y[a]).decision_function(X[b])
    return fz(o)
for g_, v_ in groups.items(): rep(f"offset {g_}", offs({g_: v_.astype(str)}))
rep("offset all cats+nflag", offs({k: groups[k].astype(str) for k in ["merchant_category", "channel", "card_type", "auth_method", "device_type", "nflag"]}))
# (3) per-segment wall weight
seg = np.minimum(nflag, 2); Wg = [.1, .2, .3, .4, .5]
res = {}
for s in range(3):
    for w in Wg: res[(s, w)] = None
mixl = lgr(mixf(C["st"]))
best_tot = np.zeros(5)
import itertools
combos = list(itertools.product(Wg, repeat=3)); A = []
for cmb in combos:
    wv = np.array(cmb)[seg]; A.append(fz((1 - wv) * mixl + wv * C["wall"]))
A = np.array(A); nest = np.array([A[np.argmax(np.delete(A, f, 1).mean(1)), f] for f in range(5)])
print("per-segment wall weight: in-sample best", combos[int(np.argmax(A.mean(1)))], flush=True); rep("per-seg wall weight NESTED", nest)
