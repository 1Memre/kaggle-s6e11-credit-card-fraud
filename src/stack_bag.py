"""Member-bagged logistic stack: NB bags, each a logistic stack on a random FRAC of the members (same nested folds),
decision values averaged across bags. Test inputs quantile-mapped (as v6). Saves oof/stack_bag_{oof,test}.npy."""
import sys, time, numpy as np, pandas as pd
from scipy.stats import rankdata
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
sys.path.insert(0, "src"); from features import folds
opt = dict(a.split("=") for a in sys.argv[1:] if "=" in a)
NB, FRAC, C = int(opt.get("NB", 20)), float(opt.get("FRAC", 0.6)), float(opt.get("C", 0.01))
O = pd.read_parquet("cache/stack_O.parquet"); T = pd.read_parquet("cache/stack_T.parquet")
for k in T.columns:
    srt = np.sort(O[k].values); q = (rankdata(T[k]) - 0.5) / len(T); T[k] = np.interp(q * (len(srt) - 1), np.arange(len(srt)), srt)
y = pd.read_csv("data/train.csv", usecols=["is_fraud"]).is_fraud.astype(int).values; F = folds(y)
mu_f = [(O.iloc[a].mean(), O.iloc[a].std()) for a, _ in F]; muA, sdA = O.mean(), O.std()
Z = [((O.iloc[a] - m) / s, (O.iloc[b] - m) / s) for (a, b), (m, s) in zip(F, mu_f)]; ZA, ZT = (O - muA) / sdA, (T - muA) / sdA
rs = np.random.RandomState(7); oof = np.zeros(len(y)); tst = np.zeros(len(T)); t0 = time.time(); cols = np.array(O.columns)
for bi in range(NB):
    sel = cols[rs.rand(len(cols)) < FRAC]
    for (a, b), (za, zb) in zip(F, Z):
        m = LogisticRegression(C=C, max_iter=3000, tol=1e-7).fit(za[sel], y[a]); oof[b] += m.decision_function(zb[sel]) / NB
    m = LogisticRegression(C=C, max_iter=3000, tol=1e-7).fit(ZA[sel], y); tst += m.decision_function(ZT[sel]) / NB
    if bi % 5 == 4: print(f"  bag {bi+1}/{NB} ({len(sel)} members) {time.time()-t0:.0f}s", flush=True)
fa = [roc_auc_score(y[b], oof[b]) for _, b in F]
print(f"bagged stack NB={NB} FRAC={FRAC}: per-fold {np.round(fa,5).tolist()} fold-mean {np.mean(fa):.5f}")
np.save("oof/stack_bag_oof.npy", oof); np.save("oof/stack_bag_test.npy", tst)
