"""29 Nov: detailed local comparison v68a / v73a / v74a on OOF (same-fold smoothing + expanded zones = full recipe).
(1) per-fold AUC; (2) bootstrap of rows within folds -> P(beat v68a), mean & 5-95% of delta; (3) private-like split simulation:
random 20%/80% public/private splits, P(file > v68a on private) and P(public says up | private up); (4) test-side vs OOF-side move vs v68a."""
import numpy as np, pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score
exec(open("src/cv_ideas29.py").read().split("K = list(C)")[0])
fold = np.zeros(n, int)
for k_, (_, b) in enumerate(F): fold[b] = k_
raw = pd.read_csv("data/train.csv", dtype=str)
def smooth(st, kv, lam, k=1):
    g = pd.factorize(pd.Series(kv).astype(str) + "#" + pd.Series(fold).astype(str))[0]; cnt = np.bincount(g); sm = np.bincount(g, weights=st)
    me = np.where(cnt[g] > 1, (sm[g] - st) / np.maximum(cnt[g] - 1, 1), st); return st + lam * (cnt[g] - 1) / (cnt[g] - 1 + k) * (me - st)
rec = lambda s: smooth(smooth(smooth(s, raw.hours_since_last_txn.values, .1), raw.account_balance_usd.str.split(".").str[0].values, .1), raw.distance_from_home_km.values, .05)
def zf(x): x = x.copy(); x[ze] = x[~ze].min() - 10 + rankdata(x[ze]) / ze.sum(); return x
S = lgr(np.load("oof/stack_combo_nndv_oof.npy"))
files = {"v68a": rec(.7 * lgr(.125 * C["st"] + .125 * C["sam2"] + .25 * C["g12"] + .5 * C["gcv"]) + .3 * C["wall"]),
         "v73a": rec(.8 * lgr(.375 * S + .625 * (.125 / .875 * C["sam2"] + .25 / .875 * C["g12"] + .5 / .875 * C["gcv"])) + .2 * C["wall"]),
         "v74a": rec(.8 * lgr(.375 * S + .125 * C["sam2"] + .5 * C["gcv"]) + .2 * C["wall"])}
files = {k: zf(v) for k, v in files.items()}
FA = {k: fm(v) for k, v in files.items()}
for k, v in FA.items(): print(f"{k}: CV {v.mean():.6f} folds {np.round(v, 5)}  delta vs v68a {(v.mean()-FA['v68a'].mean())*1e5:+.2f}e-5 ({(v>FA['v68a']).sum()}/5) {np.round((v-FA['v68a'])*1e5,1)}", flush=True)
# (2)+(3) bootstrap / split simulation using fast AUC via ranks
rng = np.random.RandomState(0)
def auc_idx(s, idx): return roc_auc_score(y[idx], s[idx])
B = 200; res = {k: [] for k in ["v73a", "v74a"]}; spl = {k: [] for k in ["v73a", "v74a"]}
for bi in range(B):
    idx = np.concatenate([rng.choice(b, len(b), replace=True) for _, b in F])
    base = auc_idx(files["v68a"], idx)
    for k in res: res[k].append(auc_idx(files[k], idx) - base)
    pub = rng.rand(n) < 0.2; pi, qi = np.where(pub)[0], np.where(~pub)[0]
    b_pub, b_pri = auc_idx(files["v68a"], pi), auc_idx(files["v68a"], qi)
    for k in spl: spl[k].append((auc_idx(files[k], pi) - b_pub, auc_idx(files[k], qi) - b_pri))
for k in res:
    d = np.array(res[k]) * 1e5; sp = np.array(spl[k]) * 1e5
    print(f"{k}: bootstrap delta mean {d.mean():+.2f}e-5 [5%..95%: {np.percentile(d,5):+.2f} .. {np.percentile(d,95):+.2f}]  P(beat v68a)={np.mean(d>0):.2f}", flush=True)
    print(f"      split sim (20% public / 80% private): P(private up)={np.mean(sp[:,1]>0):.2f}  P(public up)={np.mean(sp[:,0]>0):.2f}  "
          f"P(public DOWN | private up)={np.mean((sp[:,0]<=0)&(sp[:,1]>0))/max(np.mean(sp[:,1]>0),1e-9):.2f}  public delta sd {sp[:,0].std():.2f}e-5", flush=True)
# (4) test-side movement vs OOF-side
T68 = pd.read_csv("subs/v68a.csv").is_fraud.values
for k in ["v73a", "v74a"]:
    Tk = pd.read_csv(f"subs/{k}.csv").is_fraud.values
    d_test = 1 - spearmanr(Tk, T68).correlation; d_oof = 1 - spearmanr(files[k], files["v68a"]).correlation
    print(f"{k}: 1-rho vs v68a  OOF {d_oof:.2e}  TEST {d_test:.2e}  ratio {d_test/d_oof:.2f}", flush=True)
