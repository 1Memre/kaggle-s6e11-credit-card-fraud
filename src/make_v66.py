"""29 Nov: areebbb N30 expanded_zone (train 43,086 rows 0 fraud; test 18,440 = ours 15,811 + 2,629 extra).
CV (src/zone_areeb.py): extra 6,172 train rows, expected frauds 1.74 (P(0)=0.175), mix+zones OOF +2.0e-5 (5/5, in-sample edges).
v66a = v36a + expanded zone to the bottom (CV track); v67b = v65b + expanded zone to the bottom (public track)."""
import numpy as np, pandas as pd
from scipy.stats import rankdata, spearmanr
te = pd.read_csv("data/test.csv"); ids = te.id.values
B6 = ["is_foreign_transaction", "is_new_merchant", "used_vpn", "ip_country_mismatch", "billing_shipping_mismatch", "is_ai_generated_scam_attempt"]
cl = ((~te[B6].astype(bool).any(axis=1)) & (te.cvv_retry_count == 0) & (te.prior_disputes == 0)).values
v, r = te.velocity_score.values, te.merchant_risk_score.values
ours = (r < 13.1) | (cl & (v <= 4.1) & (r <= 33.8)) | (cl & (v <= 6.0) & (r <= 25.0))
allr = (r < 13.1) | ((v <= 4.1) & (r <= 21.5)) | ((v <= 5.8) & (r <= 20.1)) | ((v <= 10.0) & (r <= 13.6))
clr = ((v <= 4.1) & (r <= 34.6)) | ((v <= 6.0) & (r <= 25.3)) | ((v <= 10.0) & (r <= 16.8))
zall = ours | allr | (cl & clr); print("test zone rows", zall.sum(), "extra", (zall & ~ours).sum())
L = lambda p: np.log(p / (1 - p))
for src, dst in [("subs/v36a.csv", "v66a"), ("subs/v65b.csv", "v67b")]:
    p = pd.read_csv(src).set_index("id").loc[ids].is_fraud.values; s = L(np.clip(p, 1e-12, 1 - 1e-12))
    print(src, "extra rows median pct", round(float(np.median((rankdata(s) / len(s))[zall & ~ours])), 4), "max", round(float((rankdata(s) / len(s))[zall & ~ours].max()), 4))
    s2 = s.copy(); s2[zall] = s[~zall].min() - 10 + rankdata(s[zall]) / zall.sum()
    pd.DataFrame({"id": ids, "is_fraud": 1 / (1 + np.exp(-s2))}).to_csv(f"subs/{dst}.csv", index=False)
    print(dst, "1-spearman vs src", 1 - spearmanr(s, s2).correlation)
