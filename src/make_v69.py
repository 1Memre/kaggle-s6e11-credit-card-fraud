"""29 Nov: v32 stack + Samet clean members (47 'ok'; strict = ok without distill) -> new stack OOF/test; then the v68 mix
(stack 12.5% / sameer2 / gstack / gcv + Wall stack_all) with expanded zones; nested weight checks. Writes v69a if it helps."""
import sys, numpy as np, pandas as pd
from scipy.stats import rankdata, spearmanr
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
src = open("src/make_v32.py").read().split("oof = np.zeros(n)")[0]; exec(src)
base_cols = list(O.columns)
ok = pd.read_csv("cache/samet_ok.csv").iloc[:, 0].tolist(); strict = [k for k in ok if "distill" not in k]
for nm in ok:
    o = z(np.load(f"ext/samet/oof_{nm}.npy").astype(np.float64)); t = z(np.load(f"ext/samet/test_{nm}.npy").astype(np.float64))
    srt = np.sort(o); q = (rankdata(t) - 0.5) / len(t); O[f"sm_{nm}"] = o; T[f"sm_{nm}"] = np.interp(q * (len(srt) - 1), np.arange(len(srt)), srt)
def stack(cols):
    oof = np.zeros(n)
    for a, b in F:
        mu, sd = O[cols].iloc[a].mean(), O[cols].iloc[a].std(); oof[b] = LogisticRegression(C=0.03, max_iter=5000, tol=1e-8).fit((O[cols].iloc[a] - mu) / sd, y[a]).decision_function((O[cols].iloc[b] - mu) / sd)
    mu, sd = O[cols].mean(), O[cols].std(); pt = LogisticRegression(C=0.03, max_iter=5000, tol=1e-8).fit((O[cols] - mu) / sd, y).predict_proba((T[cols] - mu) / sd)[:, 1]
    return oof, pt
res = {"base": (np.load("oof/stack_v32_oof.npy"), np.load("oof/stack_v32_test.npy"))}
for tag, keys in [("ok", ok), ("strict", strict)]:
    res[tag] = stack(base_cols + [f"sm_{k}" for k in keys]); print(tag, len(keys), "stack CV", fm(res[tag][0]).mean().round(6), "base", fm(res["base"][0]).mean().round(6), flush=True)
    np.save(f"oof/stack_v69{tag}_oof.npy", res[tag][0]); np.save(f"oof/stack_v69{tag}_test.npy", res[tag][1])
# mix level, with expanded zones on OOF
tr = pd.read_csv("data/train.csv")
B6 = ["is_foreign_transaction", "is_new_merchant", "used_vpn", "ip_country_mismatch", "billing_shipping_mismatch", "is_ai_generated_scam_attempt"]
def zall(d):
    cl = ((~d[B6].astype(bool).any(axis=1)) & (d.cvv_retry_count == 0) & (d.prior_disputes == 0)).values; v, r = d.velocity_score.values, d.merchant_risk_score.values
    ours = (r < 13.1) | (cl & (v <= 4.1) & (r <= 33.8)) | (cl & (v <= 6.0) & (r <= 25.0))
    allr = (r < 13.1) | ((v <= 4.1) & (r <= 21.5)) | ((v <= 5.8) & (r <= 20.1)) | ((v <= 10.0) & (r <= 13.6))
    clr = ((v <= 4.1) & (r <= 34.6)) | ((v <= 6.0) & (r <= 25.3)) | ((v <= 10.0) & (r <= 16.8)); return ours | allr | (cl & clr)
ze = zall(tr)
lgr = lambda v: (lambda r: np.log(r / (1 - r)))((rankdata(v) - 0.5) / len(v))
def fz(x): x = x.copy(); x[ze] = x.min() - 10; return fm(x)
others = [lgr(pd.read_csv("ext/sameer2/oof.csv").nested_winner.values), lgr(np.load("ext/gstack/wide_lm_stack_nested.npy")), lgr(np.load("oof/gcv_replay_oof.npy"))]
Wl = lgr(pd.read_csv("ext/wall/oof_wall_stack.csv").sort_values("id").stack_all.values)
ref = None
for tag in ["base", "ok", "strict"]:
    S1 = lgr(res[tag][0]); rows = []
    for ws in [.125, .25, .375, .5]:
        rest = 1 - ws; mixv = ws * S1 + rest * (.125 / .875 * others[0] + .25 / .875 * others[1] + .5 / .875 * others[2])
        for ww in [0, .2, .3, .4]:
            rows.append(((ws, ww), fz(lgr((1 - ww) * lgr(mixv) + ww * Wl))))
    A = np.array([r[1] for r in rows]); names = [r[0] for r in rows]
    if ref is None: ref = A[names.index((.125, .3))]
    best = int(np.argmax(A.mean(1))); nest = np.array([A[np.argmax(np.delete(A, k, 1).mean(1)), k] for k in range(5)])
    print(f"{tag:6s} best {names[best]} CV {A[best].mean():.6f} vs v68 recipe {(A[best].mean()-ref.mean())*1e5:+.2f}e-5 ({(A[best]>ref).sum()}/5) | nested {nest.mean():.6f} {(nest.mean()-ref.mean())*1e5:+.2f}e-5 ({(nest>ref).sum()}/5) {np.round((nest-ref)*1e5,1)}", flush=True)
    for nm_, r_ in zip(names, A): print("   ", nm_, round(r_.mean(), 6))
