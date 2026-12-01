"""v47b/v48b = 0.9/0.8 * L(step AC) + 0.1/0.2 * L(mean of xiffly 11 test margins) + smoothing + zones (public experiment; xiffly cannot be CV-measured on our folds). Public track (board files, no CV): v43b = goodpjw step Z (0.95562), v44b = areebbb 'Which Signals Rank Fraud' (0.95567),
v45b = logit-rank average of Z and areebbb; each + our smoothing on non-zone rows + zero-fraud zones to the bottom (v41b recipe)."""
import numpy as np, pandas as pd
from scipy.stats import rankdata, spearmanr
lg = lambda r: np.log(r / (1 - r)); L = lambda v: lg((rankdata(v) - 0.5) / len(v))
te = pd.read_csv("data/test.csv"); tes = pd.read_csv("data/test.csv", dtype=str); ids = te.id.values
load = lambda p: pd.read_csv(p).set_index("id").loc[ids].is_fraud.values
Z, A, X, v42 = load("ext/gboard/submission_step_ac.csv"), load("ext/areeb/submission_95567.csv"), load("ext/gboard/submission_step_x.csv"), load("subs/v42b.csv")
B6 = ["is_foreign_transaction", "is_new_merchant", "used_vpn", "ip_country_mismatch", "billing_shipping_mismatch", "is_ai_generated_scam_attempt"]
clear = (~te[B6].astype(bool).any(axis=1)) & (te.cvv_retry_count == 0) & (te.prior_disputes == 0); v, r = te.velocity_score, te.merchant_risk_score
zone = ((r < 13.1) | (clear & (v <= 4.1) & (r <= 33.8)) | (clear & (v <= 6.0) & (r <= 25.0))).values; nz = ~zone
def sm(s, key, lam, k=1):
    g = pd.factorize(key)[0]; cnt = np.bincount(g); sw = np.bincount(g, weights=s)
    me = np.where(cnt[g] > 1, (sw[g] - s) / np.maximum(cnt[g] - 1, 1), s); return s + lam * (cnt[g] - 1) / (cnt[g] - 1 + k) * (me - s)
def post(s):
    s2 = s.copy(); s2[nz] = sm(sm(sm(s[nz], tes["hours_since_last_txn"][nz].values, 0.1), tes["account_balance_usd"].str.split(".").str[0][nz].values, 0.1), tes["distance_from_home_km"][nz].values, 0.05)
    s2[zone] = s2[nz].min() - 10 + (rankdata(s[zone]) / zone.sum()); return s2
rk = lambda p: rankdata(p) / len(p)
print("zone max pct  Z", round(float(rk(Z)[zone].max()), 4), " areeb", round(float(rk(A)[zone].max()), 4))
print("spearman Z~X", round(spearmanr(Z, X).correlation, 6), " Z~areeb", round(spearmanr(Z, A).correlation, 6), " areeb~X", round(spearmanr(A, X).correlation, 6))
import glob
XF = np.mean([L(np.load(p)["test_margin"]) for p in sorted(glob.glob("ext/xiffly/models/*/predictions.npz"))], axis=0)
print("spearman AC~xiffly", round(spearmanr(Z, XF).correlation, 6))
for nm, s in [("v47b", 0.9 * L(Z) + 0.1 * XF), ("v48b", 0.8 * L(Z) + 0.2 * XF)]:
    s2 = post(s); pd.DataFrame({"id": ids, "is_fraud": 1 / (1 + np.exp(-s2))}).to_csv(f"subs/{nm}.csv", index=False)
    print(nm, "vs v46b", round(spearmanr(s2, pd.read_csv("subs/v46b.csv").is_fraud.values).correlation, 6))
