"""29 Nov: kiza123123 / goutamsharma12 / kanuriviveknag members: AUC, leak jump, test drift vs v32 stack; clean ones into v32 stack
(refit); mix at FIXED v68 weights (stack 0.125, Wall 0.3) + nested small grid."""
import glob, numpy as np, pandas as pd
from scipy.stats import rankdata, spearmanr
from sklearn.linear_model import LogisticRegression
src = open("src/make_v32.py").read().split("oof = np.zeros(n)")[0]; exec(src)
lgr = lambda q: (lambda rr: np.log(rr / (1 - rr)))((rankdata(q) - 0.5) / len(q))
fo = np.zeros(n, int)
for k, (a, b) in enumerate(F): fo[b] = k
raw = pd.read_csv("data/train.csv", usecols=["hours_since_last_txn"], dtype=str).hours_since_last_txn.values
g = pd.factorize(pd.Series(raw) + "#" + pd.Series(fo).astype(str))[0]; c = np.bincount(g)
def cv(X, C=0.03):
    oof = np.zeros(n)
    for a, b in F:
        mu, sd = X[a].mean(0), X[a].std(0) + 1e-9; oof[b] = LogisticRegression(C=C, max_iter=5000, tol=1e-8).fit((X[a] - mu) / sd, y[a]).decision_function((X[b] - mu) / sd)
    return oof
so, st = np.load("oof/stack_v32_oof.npy"), np.load("oof/stack_v32_test.npy")
M = {}
for p in sorted(glob.glob("ext/nn29/*/*oof*.npy")):
    tp = p.replace("oof_", "test_").replace("_oof.npy", "_test.npy")
    if not glob.glob(tp): tp = tp.replace(".npy", "_cv.npy")
    if not glob.glob(tp): print("no test for", p); continue
    M[p.split("/")[2][:5] + ":" + p.split("/")[-1].replace(".npy", "").replace("oof_", "").replace("_oof", "")] = (np.load(p).astype(float), np.load(tp).astype(float))
M["kanur:jax"] = (pd.read_csv("ext/nn29/kanuriviveknag/oof_jax.csv").oof.values, pd.read_csv("ext/nn29/kanuriviveknag/test_jax.csv").test.values)
ok = []
for k, (o, t) in M.items():
    w = lgr(o); fa = fm(w); sm = np.bincount(g, weights=w); gm = np.where(c[g] > 1, (sm[g] - w) / np.maximum(c[g] - 1, 1), w)
    l0 = fm(cv(np.column_stack([O["gpt2"].values, w]))).mean(); l1 = fm(cv(np.column_stack([O["gpt2"].values, w, gm]))).mean(); j = (l1 - l0) * 1e5
    d_o = 1 - spearmanr(o, so).correlation; d_t = 1 - spearmanr(t, st).correlation
    flag = "OK" if (j < 2.0 and d_t / d_o < 1.3 and roc_auc_score(y, w) > 0.94 and "10f" not in k) else "--"
    if flag == "OK": ok.append(k)
    print(f"{flag} {k:34s} OOF {roc_auc_score(y, w):.5f} folds {np.round(fa,4)} jump {j:+.1f} drift {d_t/d_o:.2f}", flush=True)
print("clean:", ok, flush=True)
base_cols = list(O.columns)
for k in ok:
    o, t = M[k]; o = z(o); t = z(t); srt = np.sort(o); q = (rankdata(t) - 0.5) / len(t); O["nn_" + k] = o; T["nn_" + k] = np.interp(q * (len(srt) - 1), np.arange(len(srt)), srt)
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
ref = mixcv(so); print("v68 recipe", ref.mean().round(6), flush=True)
if ok:
    cols_ = base_cols + ["nn_" + k for k in ok]; oof = cv(O[cols_].values)
    print(f"stack +{len(ok)} {fm(oof).mean():.6f} ({(fm(oof).mean()-fm(so).mean())*1e5:+.2f}e-5, {(fm(oof)>fm(so)).sum()}/5)", flush=True)
    same = mixcv(oof); print(f"mix FIXED weights {(same.mean()-ref.mean())*1e5:+.2f}e-5 ({(same>ref).sum()}/5) {np.round((same-ref)*1e5,1)}", flush=True)
    np.save("oof/stack_v72_oof.npy", oof)
    mu, sd = O[cols_].mean(), O[cols_].std(); np.save("oof/stack_v72_test.npy", LogisticRegression(C=0.03, max_iter=5000, tol=1e-8).fit((O[cols_] - mu) / sd, y).predict_proba((T[cols_] - mu) / sd)[:, 1])
