"""v27: wide stack + 3 new alexchilton members (17 Nov), then the v18a mix and the v22a smoothing.
v27n = mix (like v18a), v27a = mix + test smoothing (like v22a)."""
import sys, numpy as np, pandas as pd
from scipy.stats import rankdata, spearmanr
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
exec("\n".join(open("src/stack_wide.py").read().split("\n")[11:15]))   # def z(v): same transform as other alex members
sys.path.insert(0, "src"); from features import folds
y = pd.read_csv("data/train.csv", usecols=["is_fraud"]).is_fraud.astype(int).values; F = folds(y); n = len(y)
O = pd.read_parquet("cache/stack_O.parquet").astype(np.float64); T = pd.read_parquet("cache/stack_T.parquet").astype(np.float64)
def stack(O, T, C=0.03):
    oof = np.zeros(n)
    for a, b in F:
        mu, sd = O.iloc[a].mean(), O.iloc[a].std(); oof[b] = LogisticRegression(C=C, max_iter=5000, tol=1e-8).fit((O.iloc[a] - mu) / sd, y[a]).decision_function((O.iloc[b] - mu) / sd)
    mu, sd = O.mean(), O.std(); pt = LogisticRegression(C=C, max_iter=5000, tol=1e-8).fit((O - mu) / sd, y).predict_proba((T - mu) / sd)[:, 1]
    return oof, pt
ref_o = np.load("oof/stack_wide_plus_v3_mlm_qmap_q17_gp_gp2_qc_yk_nb_g26_C0.03_oof.npy"); ref_t = np.load("oof/stack_wide_plus_v3_mlm_qmap_q17_gp_gp2_qc_yk_nb_g26_C0.03_test.npy")
for k in ["3d3b857be7461ed5", "a275566d38126d4f", "f9c597c5e452c78b"]:
    o = z(np.load(f"ext/alex_new/oof_{k}.npy")); t = z(np.load(f"ext/alex_new/test_{k}.npy"))
    srt = np.sort(o); q = (rankdata(t) - 0.5) / len(t); t = np.interp(q * (len(srt) - 1), np.arange(len(srt)), srt)   # --qmap
    O[f"a_{k}"] = o; T[f"a_{k}"] = t
oof1, pt1 = stack(O, T)
print(f"new stack CV {np.mean([roc_auc_score(y[b], oof1[b]) for _, b in F]):.5f} (ref {np.mean([roc_auc_score(y[b], ref_o[b]) for _, b in F]):.5f}); test rank corr vs ref {spearmanr(pt1, ref_t).correlation:.6f}", flush=True)
np.save("oof/stack_v27_oof.npy", oof1); np.save("oof/stack_v27_test.npy", pt1)
# v18a-style mix (same components and weights as src/nbr_smooth.py)
src = open("src/nbr_smooth.py").read().split("S0 = St(")[0]; exec(src)
P = lambda o, t: (L(o), L(t))
S1 = P(oof1, pt1)
sam2 = P(pd.read_csv("ext/sameer2/oof.csv").nested_winner.values, pd.read_csv("ext/sameer2/submission.csv").is_fraud.values)
g12 = P(np.load("ext/gstack/wide_lm_stack_nested.npy"), np.load("ext/gstack/wide_lm_stack_test.npy"))
gcv = P(np.load("oof/gcv_replay_oof.npy"), pd.read_csv("ext/gcv/submission_cv.csv").is_fraud.values)
v = [sum(w * p[i] for p, w in [(S1, .125), (sam2, .125), (g12, .25), (gcv, .5)]) for i in (0, 1)]
print(f"v27n mix CV {np.mean([roc_auc_score(y[b], v[0][b]) for _, b in F]):.5f} (v18a 0.95271)", flush=True)
te = pd.read_csv("data/test.csv", dtype=str)
def sm(s, key, lam, k=1):
    g = pd.factorize(key)[0]; cnt = np.bincount(g); sw = np.bincount(g, weights=s)
    me = np.where(cnt[g] > 1, (sw[g] - s) / np.maximum(cnt[g] - 1, 1), s); return s + lam * (cnt[g] - 1) / (cnt[g] - 1 + k) * (me - s)
s = v[1]; a_ = sm(sm(s, te["hours_since_last_txn"], 0.1), te["account_balance_usd"].str.split(".").str[0], 0.1)
v18 = pd.read_csv("subs/v18a.csv"); v22 = pd.read_csv("subs/v22a.csv"); assert (v18.id.astype(str).values == te.id.values).all()
for nm, val in [("v27n", s), ("v27a", a_)]:
    pd.DataFrame({"id": v18.id, "is_fraud": 1 / (1 + np.exp(-val))}).to_csv(f"subs/{nm}.csv", index=False)
    print(nm, "rank corr vs v18a", round(spearmanr(val, v18.is_fraud).correlation, 6), "vs v22a", round(spearmanr(val, v22.is_fraud).correlation, 6))
