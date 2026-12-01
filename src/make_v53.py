"""v53b = mzishran Extending Step AG (0.95758, = daoviet first top 100) + smoothing + zones (v52b recipe)."""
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
M = load("ext/pub/mzishran_95758.csv")
s2 = post(L(M)); pd.DataFrame({"id": ids, "is_fraud": 1 / (1 + np.exp(-s2))}).to_csv("subs/v53b.csv", index=False)
print("v53b vs v52b", round(spearmanr(s2, pd.read_csv("subs/v52b.csv").is_fraud.values).correlation, 6))
