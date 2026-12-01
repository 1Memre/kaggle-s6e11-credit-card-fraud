"""Robustness of the replay result: fit only on NON-zone test rows (zones are a hard rule, not a member combination),
evaluate replay OOF with zone rows forced to the bottom (same as our files). Also replay our own mix pieces as controls."""
import numpy as np, pandas as pd
from scipy.stats import rankdata
from sklearn.linear_model import Ridge
src = open("src/make_v32.py").read().split("oof = np.zeros(n)")[0]; exec(src)
lg = lambda r: np.log(r / (1 - r)); L = lambda v: lg((rankdata(v) - 0.5) / len(v))
te = pd.read_csv("data/test.csv"); tr = pd.read_csv("data/train.csv"); ids = te.id.values
B6 = ["is_foreign_transaction","is_new_merchant","used_vpn","ip_country_mismatch","billing_shipping_mismatch","is_ai_generated_scam_attempt"]
def zone(d):
    cl = (~d[B6].astype(bool).any(axis=1)) & (d.cvv_retry_count == 0) & (d.prior_disputes == 0); v, r = d.velocity_score, d.merchant_risk_score
    return ((r < 13.1) | (cl & (v <= 4.1) & (r <= 33.8)) | (cl & (v <= 6.0) & (r <= 25.0))).values
zt, zo = zone(te), zone(tr)
load = lambda p: pd.read_csv(p).set_index("id").loc[ids].is_fraud.values
mu, sd = O.mean(), O.std(); Os = ((O - mu) / sd).values; Ts = ((T - mu) / sd).values
def zb(s): s = s.copy(); s[zo] = s.min() - 10; return s
s32 = np.load("oof/stack_v32_oof.npy"); base = fm(zb(s32)); print(f"stack v32 + zones OOF {base.mean():.6f}", flush=True)
mixo = np.load("oof/stack_v32_oof.npy")
targets = {"stack_v32_test(ours)": None, "v36a(ours)": "subs/v36a.csv", "step_K(nested+36)": "ext/gboard/submission_step_k.csv", "step_Q": "ext/gboard/submission_step_q.csv",
           "step_Z": "ext/gboard/submission_step_z.csv", "areeb_95567": "ext/areeb/submission_95567.csv", "cv_led": "ext/gboard/submission_cv_led.csv"}
for nm, p in targets.items():
    t = L(np.load("oof/stack_v32_test.npy")) if p is None else L(load(p))
    m = Ridge(alpha=100).fit(Ts[~zt], t[~zt]); r2 = m.score(Ts[~zt], t[~zt]); f = fm(zb(Os @ m.coef_))
    print(f"{nm:22s} nonzone R2 {r2:.4f}  replay CV {f.mean():.6f}  vs stack {(f.mean()-base.mean())*1e5:+.1f}e-5 ({(f>base).sum()}/5)", flush=True)
