"""29 Nov: final CV-track candidates (gcv share 0.5 fixed as v68a). v75a: 'all' stack 0.5 + gcv 0.5, Wall 0.1 (grid-edge pick).
v76a (middle): 'all' stack 0.4 + sameer2 0.1 + gcv 0.5, Wall 0.15. Writes test files + OOF comparison (bootstrap) vs v68a / v74a."""
import numpy as np, pandas as pd
from scipy.stats import rankdata, spearmanr
from sklearn.metrics import roc_auc_score
# ---------- test side
exec(open("src/make_v68.py").read().split("Wt = lgr(")[0])
Wt = lgr(pd.read_csv("ext/wall/test_wall_stack.csv").set_index("id").loc[ids].stack_all.values)
sam2t = lgr(pd.read_csv("ext/sameer2/submission.csv").set_index("id").loc[ids].is_fraud.values)
g12t = lgr(np.load("ext/gstack/wide_lm_stack_test.npy")); gcvt = lgr(pd.read_csv("ext/gcv/submission_cv.csv").set_index("id").loc[ids].is_fraud.values)
STt = {k: lgr(np.load(f"oof/stack_combo_{k}_test.npy")) for k in ["all", "nndv"]}
def build(mixv, ww):
    s = rec((1 - ww) * lgr(mixv) + ww * Wt); s2 = s.copy(); s2[zall] = s[~zall].min() - 10 + rankdata(s[zall]) / zall.sum(); return s2
CANDT = {"v75a": build(.5 * STt["all"] + .5 * gcvt, .1), "v76a": build(.4 * STt["all"] + .1 * sam2t + .5 * gcvt, .15)}
v68t = pd.read_csv("subs/v68a.csv").set_index("id").loc[ids].is_fraud.values
for k, s2 in CANDT.items():
    pd.DataFrame({"id": ids, "is_fraud": 1 / (1 + np.exp(-s2))}).to_csv(f"subs/{k}.csv", index=False); print(k, "test 1-rho vs v68a", 1 - spearmanr(s2, v68t).correlation, flush=True)
# ---------- OOF side
exec(open("src/cmp_73_74.py").read().split("S = lgr(")[0])
SA = lgr(np.load("oof/stack_combo_all_oof.npy")); SN = lgr(np.load("oof/stack_combo_nndv_oof.npy"))
files = {"v68a": rec(.7 * lgr(.125 * C["st"] + .125 * C["sam2"] + .25 * C["g12"] + .5 * C["gcv"]) + .3 * C["wall"]),
         "v74a": rec(.8 * lgr(.375 * SN + .125 * C["sam2"] + .5 * C["gcv"]) + .2 * C["wall"]),
         "v75a": rec(.9 * lgr(.5 * SA + .5 * C["gcv"]) + .1 * C["wall"]),
         "v76a": rec(.85 * lgr(.4 * SA + .1 * C["sam2"] + .5 * C["gcv"]) + .15 * C["wall"])}
files = {k: zf(v) for k, v in files.items()}; FA = {k: fm(v) for k, v in files.items()}
for k, v in FA.items(): print(f"{k}: CV {v.mean():.6f} vs v68a {(v.mean()-FA['v68a'].mean())*1e5:+.2f} ({(v>FA['v68a']).sum()}/5) {np.round((v-FA['v68a'])*1e5,1)}", flush=True)
rng = np.random.RandomState(1); D = {k: [] for k in ["v74a", "v75a", "v76a"]}
for bi in range(200):
    idx = np.concatenate([rng.choice(b, len(b), replace=True) for _, b in F]); base = roc_auc_score(y[idx], files["v68a"][idx])
    for k in D: D[k].append(roc_auc_score(y[idx], files[k][idx]) - base)
for k in D:
    d = np.array(D[k]) * 1e5; print(f"{k}: bootstrap {d.mean():+.2f} [5%..95% {np.percentile(d,5):+.2f}..{np.percentile(d,95):+.2f}] P(>v68a)={np.mean(d>0):.2f}", flush=True)
d75 = np.array(D["v75a"]) - np.array(D["v74a"]); d76 = np.array(D["v76a"]) - np.array(D["v74a"])
print(f"v75a vs v74a P(better)={np.mean(d75>0):.2f} mean {d75.mean()*1e5:+.2f}; v76a vs v74a P={np.mean(d76>0):.2f} mean {d76.mean()*1e5:+.2f}")
for k in ["v75a", "v76a"]:
    Tk = pd.read_csv(f"subs/{k}.csv").is_fraud.values; T68 = pd.read_csv("subs/v68a.csv").is_fraud.values
    print(k, "move ratio test/oof", round((1 - spearmanr(Tk, T68).correlation) / (1 - spearmanr(files[k], files["v68a"]).correlation), 2))
