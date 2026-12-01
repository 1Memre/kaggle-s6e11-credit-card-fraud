"""29 Nov: DavutKursun own bank (oof_bank/test_bank): leak jump, test-side drift (1-rho vs our stack on OOF vs on test),
then (a) add to v32 stack (refit, nested folds) and (b) v68a recipe mix with the new stack, nested weight check."""
import numpy as np, pandas as pd
from scipy.stats import rankdata, spearmanr
from sklearn.linear_model import LogisticRegression
src = open("src/make_v32.py").read().split("oof = np.zeros(n)")[0]; exec(src)
lgr = lambda q: (lambda rr: np.log(rr / (1 - rr)))((rankdata(q) - 0.5) / len(q))
ob = pd.read_csv("ext/davbank/oof_bank.csv").sort_values("id"); tb = pd.read_csv("ext/davbank/test_bank.csv").sort_values("id")
fo = np.zeros(n, int)
for k, (a, b) in enumerate(F): fo[b] = k
print("fold match", (ob.fold.values == fo).mean(), flush=True)
raw = pd.read_csv("data/train.csv", usecols=["hours_since_last_txn"], dtype=str).hours_since_last_txn.values
g = pd.factorize(pd.Series(raw) + "#" + pd.Series(fo).astype(str))[0]; c = np.bincount(g)
def cv(X, C=0.03):
    oof = np.zeros(n)
    for a, b in F:
        mu, sd = X[a].mean(0), X[a].std(0) + 1e-9; oof[b] = LogisticRegression(C=C, max_iter=5000, tol=1e-8).fit((X[a] - mu) / sd, y[a]).decision_function((X[b] - mu) / sd)
    return oof
so, st = np.load("oof/stack_v32_oof.npy"), np.load("oof/stack_v32_test.npy")
cols = [k for k in ob.columns if k not in ("id", "fold")]; jump = {}
for k in cols:
    w = lgr(ob[k].values); sm = np.bincount(g, weights=w); gm = np.where(c[g] > 1, (sm[g] - w) / np.maximum(c[g] - 1, 1), w)
    l0 = fm(cv(np.column_stack([O["gpt2"].values, w]))).mean(); l1 = fm(cv(np.column_stack([O["gpt2"].values, w, gm]))).mean(); jump[k] = (l1 - l0) * 1e5
    d_o = 1 - spearmanr(ob[k].values, so).correlation; d_t = 1 - spearmanr(tb[k].values, st).correlation
    print(f"{k:16s} OOF {roc_auc_score(y, w):.5f} leak jump {jump[k]:+.1f}  1-rho vs stack: oof {d_o:.4f} test {d_t:.4f} ratio {d_t/d_o:.2f}", flush=True)
base_cols = list(O.columns)
for k in cols:
    o = z(ob[k].values.astype(float)); t = z(tb[k].values.astype(float)); srt = np.sort(o); q = (rankdata(t) - 0.5) / len(t)
    O[f"dv_{k}"] = o; T[f"dv_{k}"] = np.interp(q * (len(srt) - 1), np.arange(len(srt)), srt)
sets = {"lm+mlp": ["lm_gpt2_seed2027", "realmlp"], "lm": ["lm_gpt2_seed2027"], "all": [k for k in cols if jump[k] < 2.0]}
tr = pd.read_csv("data/train.csv")
B6_ = ["is_foreign_transaction", "is_new_merchant", "used_vpn", "ip_country_mismatch", "billing_shipping_mismatch", "is_ai_generated_scam_attempt"]
cl = ((~tr[B6_].astype(bool).any(axis=1)) & (tr.cvv_retry_count == 0) & (tr.prior_disputes == 0)).values; v, r = tr.velocity_score.values, tr.merchant_risk_score.values
ze = ((r < 13.1) | (cl & (v <= 4.1) & (r <= 33.8)) | (cl & (v <= 6.0) & (r <= 25.0)) | ((v <= 4.1) & (r <= 21.5)) | ((v <= 5.8) & (r <= 20.1)) | ((v <= 10.0) & (r <= 13.6))
      | (cl & (((v <= 4.1) & (r <= 34.6)) | ((v <= 6.0) & (r <= 25.3)) | ((v <= 10.0) & (r <= 16.8)))))
def fz(x): x = x.copy(); x[ze] = x.min() - 10; return fm(x)
CC = {"sam2": lgr(pd.read_csv("ext/sameer2/oof.csv").nested_winner.values), "g12": lgr(np.load("ext/gstack/wide_lm_stack_nested.npy")),
      "gcv": lgr(np.load("oof/gcv_replay_oof.npy")), "wall": lgr(pd.read_csv("ext/wall/oof_wall_stack.csv").sort_values("id").stack_all.values)}
def mixcv(stk, ws=.125, ww=.3):
    m = ws * lgr(stk) + (1 - ws) * (.125 / .875 * CC["sam2"] + .25 / .875 * CC["g12"] + .5 / .875 * CC["gcv"]); return fz((1 - ww) * lgr(m) + ww * CC["wall"])
ref = mixcv(so); print("v68 recipe", ref.mean().round(6), "| v32 stack", fm(so).mean().round(6), flush=True)
for tag, keys in sets.items():
    cols_ = base_cols + [f"dv_{k}" for k in keys]; oof = cv(O[cols_].values); print(f"[{tag}] stack {fm(oof).mean():.6f} ({(fm(oof).mean()-fm(so).mean())*1e5:+.2f}e-5, {(fm(oof)>fm(so)).sum()}/5)", flush=True)
    np.save(f"oof/stack_v70{tag.replace('+','')}_oof.npy", oof)
    grid = [(ws, ww) for ws in [.125, .25, .375] for ww in [.2, .3, .4]]; A = np.array([mixcv(oof, *gw) for gw in grid])
    same = A[grid.index((.125, .3))]; nest = np.array([A[np.argmax(np.delete(A, f, 1).mean(1)), f] for f in range(5)])
    print(f"   mix same weights {same.mean():.6f} {(same.mean()-ref.mean())*1e5:+.2f}e-5 ({(same>ref).sum()}/5) {np.round((same-ref)*1e5,1)} | nested grid {(nest.mean()-ref.mean())*1e5:+.2f}e-5 ({(nest>ref).sum()}/5)", flush=True)
    mu, sd = O[cols_].mean(), O[cols_].std(); pt = LogisticRegression(C=0.03, max_iter=5000, tol=1e-8).fit((O[cols_] - mu) / sd, y).predict_proba((T[cols_] - mu) / sd)[:, 1]
    np.save(f"oof/stack_v70{tag.replace('+','')}_test.npy", pt)
