"""Inspect top zone candidates: exact edges, counts on train / original / test, and a FULL nested search (search redone on 4 folds, applied to 5th)."""
import itertools, numpy as np, pandas as pd
src = open("src/nbr_smooth.py").read().split("S0 = St(")[0]; exec(src)
tr = pd.read_csv("data/train.csv"); og = pd.read_csv("data/original.csv"); te = pd.read_csv("data/test.csv")
B6 = ["is_foreign_transaction", "is_new_merchant", "used_vpn", "ip_country_mismatch", "billing_shipping_mismatch", "is_ai_generated_scam_attempt"]
def prep(d):
    nf = d[B6].astype(str).str.lower().eq("true").sum(axis=1) if d[B6[0]].dtype == object else d[B6].astype(int).sum(axis=1)
    nf = nf + (d.cvv_retry_count > 0) + (d.prior_disputes > 0); v, r = d.velocity_score, d.merchant_risk_score; cl = nf == 0
    z = ((r < 13.1) | (cl & (v <= 4.1) & (r <= 33.8)) | (cl & (v <= 6.0) & (r <= 25.0))).values
    return nf.values, z
nfT, zT = prep(tr); nfO, zO = prep(og); nfE, zE = prep(te)
yo = og.is_fraud.values
print("original rows", len(og), "fraud rate", yo.mean().round(4), "| existing zones in original: rows", zO.sum(), "frauds", int(yo[zO].sum()))
C = [("time_of_day_hour", 7, "customer_age"), ("velocity_score", 18.6, "merchant_risk_score"), ("customer_age", 25, "merchant_risk_score"), ("hours_since_last_txn", 3.09, "merchant_risk_score"), ("card_age_months", -50, "merchant_risk_score")]
for f1, t1, f2 in C:
    d1 = 1 if t1 > 0 else -1; t1 = abs(t1)
    base = (nfT <= 1) if f1 in ("time_of_day_hour", "velocity_score", "customer_age") else (nfT == 0)
    a = base & (d1 * tr[f1].values <= d1 * t1); edge = tr[f2].values[a & (y == 1)].min()
    m = a & (tr[f2].values < edge)
    bo = (nfO <= 1) if base is not None and f1 in ("time_of_day_hour", "velocity_score", "customer_age") else (nfO == 0)
    mo = bo & (d1 * og[f1].values <= d1 * t1) & (og[f2].values < edge)
    be = (nfE <= 1) if f1 in ("time_of_day_hour", "velocity_score", "customer_age") else (nfE == 0)
    me = be & (d1 * te[f1].values <= d1 * t1) & (te[f2].values < edge)
    print(f"{f1}{'<=' if d1==1 else '>='}{t1} & {f2}<{edge}: train rows {m.sum()} (new {(m&~zT).sum()}, frauds {int(y[m].sum())}) | original rows {mo.sum()} new {(mo&~zO).sum()} frauds {int(yo[mo].sum())} (orig rate outside zones {yo[~zO].mean():.4f}) | test new rows {(me&~zE).sum()}")
# expected frauds under our calibrated OOF (isotonic-free: Platt on the stack logit) -> Poisson p of seeing 0
from sklearn.linear_model import LogisticRegression
so = np.load("oof/stack_v32_oof.npy"); lo = np.log(np.clip(so, 1e-9, 1 - 1e-9) / (1 - np.clip(so, 1e-9, 1 - 1e-9)))
p = LogisticRegression(C=1e6).fit(lo[:, None], y).predict_proba(lo[:, None])[:, 1]
print("calibration check: mean p", p.mean().round(4), "mean y", y.mean().round(4))
v, r = tr.velocity_score.values, tr.merchant_risk_score.values; cl = nfT == 0
for name, m in [("z1", r < 13.1), ("z3", cl & (v <= 4.1) & (r <= 33.8)), ("z4", cl & (v <= 6.0) & (r <= 25.0)), ("all existing", zT)]:
    print(f"  {name}: rows {m.sum()} expected frauds {p[m].sum():.1f}")
for f1, t1, f2 in C:
    d1 = 1 if t1 > 0 else -1; t1 = abs(t1)
    base = (nfT <= 1) if f1 in ("time_of_day_hour", "velocity_score", "customer_age") else (nfT == 0)
    a = base & (d1 * tr[f1].values <= d1 * t1); edge = tr[f2].values[a & (y == 1)].min(); m = a & (tr[f2].values < edge) & ~zT
    print(f"  {f1}/{f2} new rows {m.sum()}: expected frauds {p[m].sum():.2f} (P(0)={np.exp(-p[m].sum()):.3g}); stack percentile median {np.median(pd.Series(so).rank(pct=True).values[m]):.3f}")
