"""29 Nov: v68a = v66a recipe (mix + smoothing + expanded zones) with DavutKursun Wall stack_all (nested, 92 members) as a mix component.
CV (src/mix_wall.py, mix+expanded zones): w=0.30 +4.24e-5 (5/5), nested weight selection +4.23e-5. stack_short NOT used (member order chosen on all labels).
Test: rec((1-w)*lgr(v32n) + w*lgr(wall stack_all)) then expanded zones to the bottom (same smoothing as v32c/v36a)."""
import numpy as np, pandas as pd
from scipy.stats import rankdata, spearmanr
te = pd.read_csv("data/test.csv"); ids = te.id.values
lgr = lambda v: (lambda r: np.log(r / (1 - r)))((rankdata(v) - 0.5) / len(v))
B6 = ["is_foreign_transaction", "is_new_merchant", "used_vpn", "ip_country_mismatch", "billing_shipping_mismatch", "is_ai_generated_scam_attempt"]
cl = ((~te[B6].astype(bool).any(axis=1)) & (te.cvv_retry_count == 0) & (te.prior_disputes == 0)).values
v, r = te.velocity_score.values, te.merchant_risk_score.values
ours = (r < 13.1) | (cl & (v <= 4.1) & (r <= 33.8)) | (cl & (v <= 6.0) & (r <= 25.0))
allr = (r < 13.1) | ((v <= 4.1) & (r <= 21.5)) | ((v <= 5.8) & (r <= 20.1)) | ((v <= 10.0) & (r <= 13.6))
clr = ((v <= 4.1) & (r <= 34.6)) | ((v <= 6.0) & (r <= 25.3)) | ((v <= 10.0) & (r <= 16.8))
zall = ours | allr | (cl & clr)
tes = pd.read_csv("data/test.csv", dtype=str)
def sm(s, key, lam, k=1):
    g = pd.factorize(key)[0]; cnt = np.bincount(g); sw = np.bincount(g, weights=s)
    me = np.where(cnt[g] > 1, (sw[g] - s) / np.maximum(cnt[g] - 1, 1), s); return s + lam * (cnt[g] - 1) / (cnt[g] - 1 + k) * (me - s)
rec = lambda s: sm(sm(sm(s, tes["hours_since_last_txn"], 0.1), tes["account_balance_usd"].str.split(".").str[0], 0.1), tes["distance_from_home_km"], 0.05)
v32n = pd.read_csv("subs/v32n.csv"); assert (v32n.id.astype(str).values == tes.id.values).all()
S = lgr(v32n.is_fraud.values)   # unsmoothed CV mix (v32c = rec(L(v32n)); v36a = v32c + zones)
Wt = lgr(pd.read_csv("ext/wall/test_wall_stack.csv").set_index("id").loc[ids].stack_all.values)
print("test corr S vs wall", round(spearmanr(S[~zall], Wt[~zall]).correlation, 5))
v66 = pd.read_csv("subs/v66a.csv").set_index("id").loc[ids].is_fraud.values
for nm, w in [("v68a", 0.30)]:
    s = rec((1 - w) * S + w * Wt); s2 = s.copy(); s2[zall] = s[~zall].min() - 10 + rankdata(s[zall]) / zall.sum()
    pd.DataFrame({"id": ids, "is_fraud": 1 / (1 + np.exp(-s2))}).to_csv(f"subs/{nm}.csv", index=False)
    print(nm, "1-spearman vs v66a", 1 - spearmanr(s2, v66).correlation)
