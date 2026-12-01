"""29 Nov: areebbb 'expanded_zone' (N30): 43,086 train / 18,440 test rows with 0 train frauds. Is the extension real?
Expected frauds under calibrated stack in the extra rows (Poisson P(0)) + per-fold AUC gain on mix+zones OOF."""
import numpy as np, pandas as pd
src = open("src/nbr_smooth.py").read().split("S0 = St(")[0]; exec(src)
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
tr = pd.read_csv("data/train.csv"); te = pd.read_csv("data/test.csv")
B6 = ["is_foreign_transaction", "is_new_merchant", "used_vpn", "ip_country_mismatch", "billing_shipping_mismatch", "is_ai_generated_scam_attempt"]
def zs(d):
    nf = (d[B6].astype(int).sum(axis=1) + (d.cvv_retry_count > 0) + (d.prior_disputes > 0)).values; cl = nf == 0
    v, r = d.velocity_score.values, d.merchant_risk_score.values
    ours = (r < 13.1) | (cl & (v <= 4.1) & (r <= 33.8)) | (cl & (v <= 6.0) & (r <= 25.0))
    allr = (r < 13.1) | ((v <= 4.1) & (r <= 21.5)) | ((v <= 5.8) & (r <= 20.1)) | ((v <= 10.0) & (r <= 13.6))
    clr = ((v <= 4.1) & (r <= 34.6)) | ((v <= 6.0) & (r <= 25.3)) | ((v <= 10.0) & (r <= 16.8))
    return ours, allr | (cl & clr)
zo, ze = zs(tr); to, tez = zs(te)
print("train ours", zo.sum(), "expanded", ze.sum(), "extra", (ze & ~zo).sum(), "frauds in expanded", int(y[ze].sum()), "| ours not in expanded", (zo & ~ze).sum())
print("test ours", to.sum(), "expanded", tez.sum(), "extra", (tez & ~to).sum())
so = np.load("oof/stack_v32_oof.npy"); lo = L(so)
p = LogisticRegression(C=1e6).fit(lo[:, None], y).predict_proba(lo[:, None])[:, 1]
ex = ze & ~zo
print(f"extra rows: expected frauds {p[ex].sum():.2f}  P(0)={np.exp(-p[ex].sum()):.3g}  stack pct median {np.median(pd.Series(so).rank(pct=True).values[ex]):.3f}")
comps = [L(so), L(pd.read_csv("ext/sameer2/oof.csv").nested_winner.values), L(np.load("ext/gstack/wide_lm_stack_nested.npy")), L(np.load("oof/gcv_replay_oof.npy"))]
s = sum(w * c for w, c in zip((.125, .125, .25, .5), comps))
s0 = s.copy(); s0[zo] = s.min() - 10; s1 = s0.copy(); s1[ze] = s.min() - 10
d = np.array([roc_auc_score(y[b], s1[b]) - roc_auc_score(y[b], s0[b]) for a, b in F]) * 1e5
print("mix+zones OOF AUC gain from expanded zone", d.mean().round(2), "e-5 per fold", d.round(2), f"({(d > 0).sum()}/5)")
