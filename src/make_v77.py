"""30 Nov: more aggressive CV candidates beyond v76a: v77a = 'all' stack 0.6 + gcv 0.4, Wall 0.1 (fine-grid nested pick +13.4).
Compare v75a / v76a / v77a vs v68a on OOF (full recipe) + bootstrap; write v77a test file."""
import numpy as np, pandas as pd
from scipy.stats import rankdata, spearmanr
from sklearn.metrics import roc_auc_score
exec(open("src/make_final_cands.py").read().split("CANDT = ")[0])
s2 = build(.6 * STt["all"] + .4 * gcvt, .1); pd.DataFrame({"id": ids, "is_fraud": 1 / (1 + np.exp(-s2))}).to_csv("subs/v77a.csv", index=False)
exec(open("src/cmp_73_74.py").read().split("S = lgr(")[0])
SA = lgr(np.load("oof/stack_combo_all_oof.npy"))
files = {"v68a": rec(.7 * lgr(.125 * C["st"] + .125 * C["sam2"] + .25 * C["g12"] + .5 * C["gcv"]) + .3 * C["wall"]),
         "v75a": rec(.9 * lgr(.5 * SA + .5 * C["gcv"]) + .1 * C["wall"]), "v76a": rec(.85 * lgr(.4 * SA + .1 * C["sam2"] + .5 * C["gcv"]) + .15 * C["wall"]),
         "v77a": rec(.9 * lgr(.6 * SA + .4 * C["gcv"]) + .1 * C["wall"])}
files = {k: zf(v) for k, v in files.items()}; FA = {k: fm(v) for k, v in files.items()}
for k, v in FA.items(): print(f"{k}: CV {v.mean():.6f} vs v68a {(v.mean()-FA['v68a'].mean())*1e5:+.2f} ({(v>FA['v68a']).sum()}/5) vs v76a {(v.mean()-FA['v76a'].mean())*1e5:+.2f} ({(v>FA['v76a']).sum()}/5)", flush=True)
rng = np.random.RandomState(2); D = {k: [] for k in ["v75a", "v77a"]}
for bi in range(200):
    idx = np.concatenate([rng.choice(b, len(b), replace=True) for _, b in F]); base = roc_auc_score(y[idx], files["v76a"][idx])
    for k in D: D[k].append(roc_auc_score(y[idx], files[k][idx]) - base)
for k in D: d = np.array(D[k]) * 1e5; print(f"{k} vs v76a bootstrap {d.mean():+.2f} [5%..95% {np.percentile(d,5):+.2f}..{np.percentile(d,95):+.2f}] P(>v76a)={np.mean(d>0):.2f}", flush=True)
T76 = pd.read_csv("subs/v76a.csv").is_fraud.values
for k in ["v75a", "v77a"]:
    Tk = pd.read_csv(f"subs/{k}.csv").is_fraud.values; print(k, "test/oof move ratio vs v76a", round((1 - spearmanr(Tk, T76).correlation) / (1 - spearmanr(files[k], files["v76a"]).correlation), 2))
