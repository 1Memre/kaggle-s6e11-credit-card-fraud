"""CV idea: does the space we average the 4 mix pieces in matter? logit-rank (current) vs plain rank vs z-scored logit vs power-mean ranks."""
import numpy as np, pandas as pd
from scipy.stats import rankdata, norm
src = open("src/nbr_smooth.py").read().split("S0 = St(")[0]; exec(src)
raw = [np.load("oof/stack_v32_oof.npy"), pd.read_csv("ext/sameer2/oof.csv").nested_winner.values, np.load("ext/gstack/wide_lm_stack_nested.npy"), np.load("oof/gcv_replay_oof.npy")]
w = np.array([.125, .125, .25, .5])
R = [(rankdata(v) - 0.5) / len(v) for v in raw]
tr = pd.read_csv("data/train.csv")
B6 = ["is_foreign_transaction","is_new_merchant","used_vpn","ip_country_mismatch","billing_shipping_mismatch","is_ai_generated_scam_attempt"]
cl = (~tr[B6].astype(bool).any(axis=1)) & (tr.cvv_retry_count == 0) & (tr.prior_disputes == 0); v, r = tr.velocity_score, tr.merchant_risk_score
zone = ((r < 13.1) | (cl & (v <= 4.1) & (r <= 33.8)) | (cl & (v <= 6.0) & (r <= 25.0))).values
def z(s): s = s.copy(); s[zone] = s.min() - 10; return s
spaces = {"logit-rank (now)": sum(wi * np.log(q / (1 - q)) for wi, q in zip(w, R)),
          "rank": sum(wi * q for wi, q in zip(w, R)),
          "probit-rank": sum(wi * norm.ppf(q) for wi, q in zip(w, R)),
          "log-rank (geom)": sum(wi * np.log(q) for wi, q in zip(w, R)),
          "log(1-rank) (geom of 1-r)": -sum(wi * np.log(1 - q) for wi, q in zip(w, R))}
base = fm(z(spaces["logit-rank (now)"]))
for k, s in spaces.items():
    f = fm(z(s)); print(f"{k:28s} {f.mean():.6f}  diff {(f.mean()-base.mean())*1e5:+.2f}e-5  up {(f>base).sum()}/5")
