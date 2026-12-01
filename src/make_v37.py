"""v37a = goodpjw step I (144 members incl. busya, nested +16.5, public 0.95504; zones 1-4 already at the bottom)
+ our test smoothing (hours 0.1, balance int 0.1, distance 0.05), then zone rows sent back to the bottom (smoothing may lift them)."""
import numpy as np, pandas as pd
from scipy.stats import rankdata, spearmanr
lg = lambda r: np.log(r / (1 - r)); L = lambda v: lg((rankdata(v) - 0.5) / len(v))
te = pd.read_csv("data/test.csv"); tes = pd.read_csv("data/test.csv", dtype=str); ids = te.id.values
load = lambda p: pd.read_csv(p).set_index("id").loc[ids].is_fraud.values
I, H, v36b = load("ext/gboard/submission_step_i.csv"), load("ext/gboard/submission_step_h.csv"), load("subs/v36b.csv")
B6 = ["is_foreign_transaction", "is_new_merchant", "used_vpn", "ip_country_mismatch", "billing_shipping_mismatch", "is_ai_generated_scam_attempt"]
clear = (~te[B6].astype(bool).any(axis=1)) & (te.cvv_retry_count == 0) & (te.prior_disputes == 0); v, r = te.velocity_score, te.merchant_risk_score
zone = ((r < 13.1) | (clear & (v <= 4.1) & (r <= 33.8)) | (clear & (v <= 6.0) & (r <= 25.0))).values
rI = rankdata(I) / len(I); print("step I: zone rows max percentile", round(float(rI[zone].max()), 4), "| zone rows", zone.sum(), "| I vs H", round(spearmanr(I, H).correlation, 6), "| I vs v36b", round(spearmanr(I, v36b).correlation, 6))
def sm(s, key, lam, k=1):
    g = pd.factorize(key)[0]; cnt = np.bincount(g); sw = np.bincount(g, weights=s)
    me = np.where(cnt[g] > 1, (sw[g] - s) / np.maximum(cnt[g] - 1, 1), s); return s + lam * (cnt[g] - 1) / (cnt[g] - 1 + k) * (me - s)
nz = ~zone; s = L(I)
s2 = s.copy(); s2[nz] = sm(sm(sm(s[nz], tes["hours_since_last_txn"][nz].values, 0.1), tes["account_balance_usd"].str.split(".").str[0][nz].values, 0.1), tes["distance_from_home_km"][nz].values, 0.05)
s2[zone] = s2[nz].min() - 10 + (rankdata(s[zone]) / zone.sum())
pd.DataFrame({"id": ids, "is_fraud": 1 / (1 + np.exp(-s2))}).to_csv("subs/v37a.csv", index=False)
print("v37a vs step I", round(spearmanr(s2, I).correlation, 6), "| vs v36b", round(spearmanr(s2, v36b).correlation, 6))
