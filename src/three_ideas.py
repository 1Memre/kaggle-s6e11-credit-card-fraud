"""Three stacker-level out-of-box ideas on the full wide stack (176 members, honest folds; baseline L2 LR C=0.03 = 0.95254):
1) GAM stacker: cubic-spline expansion of the strongest members (nonlinear per-member calibration), rest linear.
2) kNN in member-profile space: rows whose 176 member scores look alike (PCA 12) share label behaviour the linear stacker misses;
   kNN label mean (k neighbours from the training folds) as a 2nd-stage input next to the stack score.
3) Hard-example weighted stacker: up-weight rows in the ranking-relevant zone (top-scored part where positives and negatives mix)."""
import sys, numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import SplineTransformer
from sklearn.decomposition import PCA
from sklearn.neighbors import NearestNeighbors
from sklearn.metrics import roc_auc_score
sys.path.insert(0, "src"); from features import folds
y = pd.read_csv("data/train.csv", usecols=["is_fraud"]).is_fraud.astype(int).values; F = folds(y); n = len(y)
fm = lambda s: np.array([roc_auc_score(y[b], s[b]) for _, b in F])
O = pd.read_parquet("cache/stack_O.parquet").astype(np.float64).values
def lr(Xa, ya, Xb, C=0.03, w=None):
    mu, sd = Xa.mean(0), Xa.std(0) + 1e-9
    return LogisticRegression(C=C, max_iter=5000, tol=1e-7).fit((Xa - mu) / sd, ya, sample_weight=w).decision_function((Xb - mu) / sd)
base = np.zeros(n)
for a, b in F: base[b] = lr(O[a], y[a], O[b])
B = fm(base); print(f"baseline stack {B.mean():.5f}", flush=True)
# 1) GAM stacker
m0 = LogisticRegression(C=0.03, max_iter=5000).fit((O - O.mean(0)) / O.std(0), y); top = np.argsort(-np.abs(m0.coef_[0]))
for K in (10, 25):
    o = np.zeros(n)
    for a, b in F:
        st = SplineTransformer(n_knots=5, degree=3, extrapolation="linear").fit(O[a][:, top[:K]])
        Xa = np.hstack([O[a], st.transform(O[a][:, top[:K]])]); Xb = np.hstack([O[b], st.transform(O[b][:, top[:K]])]); o[b] = lr(Xa, y[a], Xb)
    r = fm(o); print(f"1) GAM stacker splines on top {K}: {(r.mean()-B.mean())*1e5:+.1f}e-5 ({sum(r > B)}/5)", flush=True)
# 2) kNN in member-profile space
for k in (50, 300):
    o = np.zeros(n)
    for a, b in F:
        mu, sd = O[a].mean(0), O[a].std(0) + 1e-9; p = PCA(12, random_state=0).fit((O[a] - mu) / sd)
        Za, Zb = p.transform((O[a] - mu) / sd), p.transform((O[b] - mu) / sd)
        nn = NearestNeighbors(n_neighbors=k + 1).fit(Za)
        ia = nn.kneighbors(Za, return_distance=False)[:, 1:]; ib = nn.kneighbors(Zb, n_neighbors=k, return_distance=False)
        ka, kb = y[a][ia].mean(1), y[a][ib].mean(1)
        # 2nd stage on [stack OOF, kNN]; stack OOF for rows a = honest OOF from the baseline run
        o[b] = lr(np.column_stack([base[a], ka]), y[a], np.column_stack([base[b], kb]), C=1.0)
    r = fm(o); print(f"2) member-space kNN k={k}: {(r.mean()-B.mean())*1e5:+.1f}e-5 ({sum(r > B)}/5)", flush=True)
# 3) hard-example weighting
for q, alpha in [(0.8, 2.0), (0.8, 5.0), (0.95, 5.0)]:
    o = np.zeros(n)
    for a, b in F:
        thr = np.quantile(base[a], q); w = np.where(base[a] >= thr, alpha, 1.0); o[b] = lr(O[a], y[a], O[b], w=w)
    r = fm(o); print(f"3) weight x{alpha} on top {int((1-q)*100)}%: {(r.mean()-B.mean())*1e5:+.1f}e-5 ({sum(r > B)}/5)", flush=True)
