"""Zero-fraud zones (public finding by daoviet / goodpjw / Weni Mohamed): send rows in these zones to the bottom of the ranking.
z1: merchant_risk_score < 13.1;  with all 8 risk flags clear (6 booleans + cvv_retry_count==0 + prior_disputes==0 — assumed):
z2: velocity<=4.1 & risk<=20.0;  z3: velocity<=4.1 & risk<=33.8;  z4: velocity<=6.0 & risk<=25.0.
Check fraud counts on train, then the AUC effect on our CV-best mix OOF (v32n mix) per fold; also a nested re-fit of z1's edge."""
import sys, numpy as np, pandas as pd
src = open("src/nbr_smooth.py").read().split("S0 = St(")[0]; exec(src)
tr = pd.read_csv("data/train.csv")
B6 = ["is_foreign_transaction", "is_new_merchant", "used_vpn", "ip_country_mismatch", "billing_shipping_mismatch", "is_ai_generated_scam_attempt"]
clear = (~tr[B6].astype(bool).any(axis=1)) & (tr.cvv_retry_count == 0) & (tr.prior_disputes == 0)
v, r = tr.velocity_score, tr.merchant_risk_score
Z = {"z1": r < 13.1, "z2": clear & (v <= 4.1) & (r <= 20.0), "z3": clear & (v <= 4.1) & (r <= 33.8), "z4": clear & (v <= 6.0) & (r <= 25.0)}
allz = Z["z1"] | Z["z2"] | Z["z3"] | Z["z4"]
for k, m in list(Z.items()) + [("any", allz)]: print(f"{k}: rows {m.sum():6d}  frauds {int(y[m.values].sum())}", flush=True)
print("clear-flag rows", int(clear.sum()), "frauds among them", int(y[clear.values].sum()), flush=True)
comps = [L(np.load("oof/stack_v32_oof.npy")), L(pd.read_csv("ext/sameer2/oof.csv").nested_winner.values), L(np.load("ext/gstack/wide_lm_stack_nested.npy")), L(np.load("oof/gcv_replay_oof.npy"))]
s = sum(w * c for w, c in zip((.125, .125, .25, .5), comps)); B = fm(s); print(f"v32 mix OOF {B.mean():.5f}", flush=True)
for k in ["z1", "z2", "z3", "z4"]:
    s2 = s.copy(); s2[Z[k].values] = s.min() - 10; r_ = fm(s2); print(f"force {k} to bottom: {(r_.mean()-B.mean())*1e5:+.2f}e-5 ({sum(r_ > B)}/5)", flush=True)
s2 = s.copy(); s2[allz.values] = s.min() - 10; r_ = fm(s2); print(f"force ALL zones: {(r_.mean()-B.mean())*1e5:+.2f}e-5 ({sum(r_ > B)}/5) per-fold {np.round((r_-B)*1e5,2).tolist()}", flush=True)
# where do zone rows sit in our ranking?
rk = (pd.Series(s).rank(pct=True)).values; print("our percentile of zone rows: median", round(float(np.median(rk[allz.values])), 4), " max", round(float(rk[allz.values].max()), 4), flush=True)
# nested: refit z1 edge on 4 folds (largest t with zero fraud), apply to 5th
res = []
for k_, (a, b) in enumerate(F):
    ra = r.values[a]; ya = y[a]; t = np.sort(ra[ya == 1])[0]; m = np.zeros(n, bool); m[b] = r.values[b] < t
    s2 = s.copy(); s2[m] = s.min() - 10; res.append(roc_auc_score(y[b], s2[b]) - roc_auc_score(y[b], s[b])); print(f"  nested z1 fold {k_}: edge {t}, frauds in held-out zone {int(y[m].sum())}, diff {res[-1]*1e5:+.2f}e-5", flush=True)
