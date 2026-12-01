"""27 Nov: extra zero-fraud zone from mzishran 'Extending Step AG' / daoviet: z2' = velocity<=4.1 & merchant_risk<=20 WITHOUT the
clean-flag requirement (train 2,235 extra rows, 0 fraud; test 919 extra rows). CV on stack v32 OOF: +0.74e-5 (5/5).
v54a = v36a + z2' to the bottom (CV track); v55b = v53b + z2' to the bottom (public track)."""
import numpy as np, pandas as pd
from scipy.stats import rankdata, spearmanr
te = pd.read_csv("data/test.csv"); ids = te.id.values
B6 = ["is_foreign_transaction", "is_new_merchant", "used_vpn", "ip_country_mismatch", "billing_shipping_mismatch", "is_ai_generated_scam_attempt"]
cl = (~te[B6].astype(bool).any(axis=1)) & (te.cvv_retry_count == 0) & (te.prior_disputes == 0); v, r = te.velocity_score, te.merchant_risk_score
ours = ((r < 13.1) | (cl & (v <= 4.1) & (r <= 33.8)) | (cl & (v <= 6.0) & (r <= 25.0))).values
zall = ours | ((v <= 4.1) & (r <= 20.0)).values
L = lambda p: np.log(p / (1 - p))
for src, dst in [("subs/v36a.csv", "v54a"), ("subs/v53b.csv", "v55b")]:
    p = pd.read_csv(src).set_index("id").loc[ids].is_fraud.values; s = L(np.clip(p, 1e-12, 1 - 1e-12))
    print(src, "old zone rows max pct", round(float((rankdata(s) / len(s))[ours].max()), 4), "| new rows max pct", round(float((rankdata(s) / len(s))[zall & ~ours].max()), 4))
    s2 = s.copy(); s2[zall] = s[~zall].min() - 10 + rankdata(s[zall]) / zall.sum()
    pd.DataFrame({"id": ids, "is_fraud": 1 / (1 + np.exp(-s2))}).to_csv(f"subs/{dst}.csv", index=False)
    print(dst, "zone rows", zall.sum(), "spearman vs src", round(spearmanr(s, s2).correlation, 6))
