"""v57b = dennis 0.95779 + smoothing x2; v58b = dennis + 10% clipped gap toward our CV file v36a, + normal post; v59b = both."""
import numpy as np, pandas as pd
from scipy.stats import rankdata, spearmanr
lg = lambda r: np.log(r / (1 - r)); L = lambda v: lg((rankdata(v) - 0.5) / len(v))
te = pd.read_csv("data/test.csv"); tes = pd.read_csv("data/test.csv", dtype=str); ids = te.id.values
load = lambda p: pd.read_csv(p).set_index("id").loc[ids].is_fraud.values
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
# --- variants on top of dennis 0.95779 (v56b = post(L(D)) scored 0.95786) ---
def post_k(s, f):  # smoothing strength x f
    s2 = s.copy(); s2[nz] = sm(sm(sm(s[nz], tes["hours_since_last_txn"][nz].values, 0.1 * f), tes["account_balance_usd"].str.split(".").str[0][nz].values, 0.1 * f), tes["distance_from_home_km"][nz].values, 0.05 * f)
    s2[zone] = s2[nz].min() - 10 + (rankdata(s[zone]) / zone.sum()); return s2
D = L(load("ext/pub779/dennis.csv")); A = L(load("subs/v36a.csv"))
gap = A - D; cap = np.quantile(np.abs(gap[nz]), 0.985); g = np.clip(gap, -cap, cap)
v56 = pd.read_csv("subs/v56b.csv").set_index("id").loc[ids].is_fraud.values
for nm, s2 in [("v57b", post_k(D, 2.0)), ("v58b", post(D + 0.10 * g)), ("v59b", post_k(D + 0.10 * g, 2.0))]:
    pd.DataFrame({"id": ids, "is_fraud": 1 / (1 + np.exp(-s2))}).to_csv(f"subs/{nm}.csv", index=False)
    print(nm, "1-spearman vs v56b", round(1 - spearmanr(s2, v56).correlation, 7))
