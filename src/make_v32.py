"""v32 = v28 + C1 (alexchilton 3 new members + yekenot RealMLP new version; clean-stack CV +1.5e-5, 5/5). Below: original v28 doc.
v28: wide stack + busyaprime bank (53 members, leak-test clean; clean-stack CV +6.0e-5, 5/5), then the v18 mix (weights re-checked with a
nested grid) and the v22 test smoothing. v28n = mix, v28a = mix + smoothing."""
import sys, itertools, numpy as np, pandas as pd
from scipy.stats import rankdata, spearmanr
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
exec("\n".join(open("src/stack_wide.py").read().split("\n")[11:15]))
sys.path.insert(0, "src"); from features import folds
y = pd.read_csv("data/train.csv", usecols=["is_fraud"]).is_fraud.astype(int).values; F = folds(y); n = len(y)
fm = lambda s: np.array([roc_auc_score(y[b], s[b]) for _, b in F])
O = pd.read_parquet("cache/stack_O.parquet").astype(np.float64); T = pd.read_parquet("cache/stack_T.parquet").astype(np.float64)
man = pd.read_csv("ext/busya/manifest.csv"); oo = np.load("ext/busya/oof.npy"); tt = np.load("ext/busya/test.npy")
EXTRA = True
oo = np.column_stack([oo, np.load("ext/busya/tabm_oof.npy")]); tt = np.column_stack([tt, np.load("ext/busya/tabm_test.npy")])
for j, nm in enumerate(list(man.name) + ["tabm_extra"]):
    o = z(oo[:, j]); t = z(tt[:, j]); srt = np.sort(o); q = (rankdata(t) - 0.5) / len(t); t = np.interp(q * (len(srt) - 1), np.arange(len(srt)), srt)
    O[f"bz_{nm}"] = o; T[f"bz_{nm}"] = t
for k in ["3d3b857be7461ed5", "a275566d38126d4f", "f9c597c5e452c78b"]:
    o = z(np.load(f"ext/alex_new/oof_{k}.npy")); t = z(np.load(f"ext/alex_new/test_{k}.npy"))
    srt = np.sort(o); q = (rankdata(t) - 0.5) / len(t); O[f"a_{k}"] = o; T[f"a_{k}"] = np.interp(q * (len(srt) - 1), np.arange(len(srt)), srt)
o = z(pd.read_csv("ext/yk_tab_v16/oof_preds.csv").sort_values("id").is_fraud.values.astype(np.float64)); t = z(pd.read_csv("ext/yk_tab_v16/submission.csv").sort_values("id").is_fraud.values.astype(np.float64))
srt = np.sort(o); q = (rankdata(t) - 0.5) / len(t); O["yk_tab_v16"] = o; T["yk_tab_v16"] = np.interp(q * (len(srt) - 1), np.arange(len(srt)), srt)
oof = np.zeros(n)
for a, b in F:
    mu, sd = O.iloc[a].mean(), O.iloc[a].std(); oof[b] = LogisticRegression(C=0.03, max_iter=5000, tol=1e-8).fit((O.iloc[a] - mu) / sd, y[a]).decision_function((O.iloc[b] - mu) / sd)
mu, sd = O.mean(), O.std(); pt = LogisticRegression(C=0.03, max_iter=5000, tol=1e-8).fit((O - mu) / sd, y).predict_proba((T - mu) / sd)[:, 1]
print(f"stack v32 ({O.shape[1]} members) CV {fm(oof).mean():.5f}", flush=True)
np.save("oof/stack_v32_oof.npy", oof); np.save("oof/stack_v32_test.npy", pt)
src = open("src/nbr_smooth.py").read().split("S0 = St(")[0]; exec(src)
P = lambda o, t: (L(o), L(t))
S1 = P(oof, pt); sam2 = P(pd.read_csv("ext/sameer2/oof.csv").nested_winner.values, pd.read_csv("ext/sameer2/submission.csv").is_fraud.values)
g12 = P(np.load("ext/gstack/wide_lm_stack_nested.npy"), np.load("ext/gstack/wide_lm_stack_test.npy"))
gcv = P(np.load("oof/gcv_replay_oof.npy"), pd.read_csv("ext/gcv/submission_cv.csv").is_fraud.values)
comps = [S1, sam2, g12, gcv]
mix = lambda w, i: sum(wi * c[i] for wi, c in zip(w, comps))
w18 = (.125, .125, .25, .5); print(f"v18 weights mix CV {fm(mix(w18, 0)).mean():.5f}", flush=True)
grid = [(.125, .125, .25, .5)] or [w for w in itertools.product(*[np.arange(0, 1.01, 0.125)] * 4) if abs(sum(w) - 1) < 1e-9]
A = np.array([fm(mix(w, 0)) for w in grid])
nest = [A[np.argmax(np.delete(A, f, 1).mean(1)), f] for f in range(5)]; best = grid[np.argmax(A.mean(1))]
print(f"nested-grid mix {np.mean(nest):.5f}; in-sample best {best} -> {A.mean(1).max():.5f}", flush=True)
te = pd.read_csv("data/test.csv", dtype=str)
def sm(s, key, lam, k=1):
    g = pd.factorize(key)[0]; cnt = np.bincount(g); sw = np.bincount(g, weights=s)
    me = np.where(cnt[g] > 1, (sw[g] - s) / np.maximum(cnt[g] - 1, 1), s); return s + lam * (cnt[g] - 1) / (cnt[g] - 1 + k) * (me - s)
v18 = pd.read_csv("subs/v18a.csv"); v22 = pd.read_csv("subs/v22a.csv"); assert (v18.id.astype(str).values == te.id.values).all()
for tag, w in [("v32", w18),]:
    s = mix(w, 1); a_ = sm(sm(s, te["hours_since_last_txn"], 0.1), te["account_balance_usd"].str.split(".").str[0], 0.1)
    for nm, val in [(tag + "n", s), (tag + "a", a_)]:
        pd.DataFrame({"id": v18.id, "is_fraud": 1 / (1 + np.exp(-val))}).to_csv(f"subs/{nm}.csv", index=False)
        print(nm, "spearman vs v18a %.6f vs v22a %.6f" % (spearmanr(val, v18.is_fraud).correlation, spearmanr(val, v22.is_fraud).correlation), flush=True)
