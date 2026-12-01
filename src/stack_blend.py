"""Second-level diversity: nested hill-climbing rank blend (greedy, with replacement) over the v5 stack inputs,
then mix with the v5 logistic stack. Everything nested on the same 5 folds; scores are per-fold AUC means."""
import sys, time, numpy as np, pandas as pd
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score
sys.path.insert(0, "src"); from features import folds
O = pd.read_parquet("cache/stack_O.parquet"); T = pd.read_parquet("cache/stack_T.parquet")
y = pd.read_csv("data/train.csv", usecols=["is_fraud"]).is_fraud.astype(int).values
F = folds(y); t0 = time.time()
def fast_auc(yy, s):
    r = rankdata(s); n1 = yy.sum(); n0 = len(yy) - n1
    return (r[yy == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)
def hill(Oa, ya, cands, iters=25):
    R = {c: rankdata(Oa[c].values) / len(ya) for c in cands}
    w = {c: 0 for c in cands}; best = max(cands, key=lambda c: fast_auc(ya, R[c])); w[best] = 1; cur = R[best].copy(); score = fast_auc(ya, cur)
    for _ in range(iters):
        tot = sum(w.values()); trial = [(fast_auc(ya, (cur * tot + R[c]) / (tot + 1)), c) for c in cands]
        s, c = max(trial)
        if s <= score + 1e-7: break
        cur = (cur * tot + R[c]) / (tot + 1); w[c] += 1; score = s
    return {c: v for c, v in w.items() if v}
lr_oof = np.load("oof/stack_wide_plus_v3_mlm_C0.01_oof.npy"); lr_test = np.load("oof/stack_wide_plus_v3_mlm_C0.01_test.npy")
# candidate pool: 30 members with the best single AUC (keeps the search fast; hill climbing picks from these)
from sklearn.linear_model import LogisticRegression
mu, sd = O.mean(), O.std(); wlr = LogisticRegression(C=0.01, max_iter=5000).fit((O - mu) / sd, y).coef_[0]
cands = [O.columns[i] for i in np.argsort(-wlr)[:30]]   # the 30 members the logistic stack leans on most
print("candidates:", cands[:10], "...")
hc_oof = np.zeros(len(y)); res = []
for k, (a, b) in enumerate(F):
    w = hill(O.iloc[a], y[a], cands)
    hc_oof[b] = sum(v * rankdata(O[c].values[b]) / len(b) for c, v in w.items()) / sum(w.values())
    print(f"fold {k}: hill weights {w}  ({time.time()-t0:.0f}s)", flush=True)
alphas = [0, 0.2, 0.3, 0.5, 0.7, 1.0]
for al in alphas:
    fa = []
    for a, b in F:
        mix = (1 - al) * rankdata(lr_oof[b]) / len(b) + al * rankdata(hc_oof[b]) / len(b)
        fa.append(roc_auc_score(y[b], mix))
    res.append((al, np.mean(fa), fa)); print(f"alpha(hill)={al:.1f}  fold-mean {np.mean(fa):.5f}  per-fold {np.round(fa,5).tolist()}")
wfull = hill(O, y, cands); print("full-data hill weights:", wfull)
hc_test = sum(v * rankdata(T[c].values) / len(T) for c, v in wfull.items()) / sum(wfull.values())
np.save("oof/hill_oof.npy", hc_oof); np.save("oof/hill_test.npy", hc_test)
for al in (0.3, 0.5):
    pt = (1 - al) * rankdata(lr_test) / len(lr_test) + al * hc_test
    pd.DataFrame({"id": pd.read_csv("data/test.csv", usecols=["id"]).id, "is_fraud": pt}).to_csv(f"subs/blend_lr_hill_a{al}.csv", index=False)
