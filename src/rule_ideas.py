"""Three rule-based out-of-box ideas, all NESTED (rules found on 4 folds, scored on the 5th), on top of v36a's base
(v32 mix OOF with zones 1-4 at the bottom):
R1) more zero-fraud boxes: within each auth_method x channel cell (rows with all 8 flags clear), a decile box on velocity x merchant_risk
    with 0 frauds and >= 300 rows, not already in zones 1-4 -> bottom.
R2) near-certain fraud boxes: flag-count x auth_method x top deciles of velocity/risk cells with fraud rate >= 50% and >= 100 rows -> top.
R3) soft near-zero cells: decile cells (velocity x risk) of flag-clear rows with fraud rate <= 0.1% -> score minus delta (not forced)."""
import sys, numpy as np, pandas as pd
src = open("src/nbr_smooth.py").read().split("S0 = St(")[0]; exec(src)
tr = pd.read_csv("data/train.csv")
B6 = ["is_foreign_transaction", "is_new_merchant", "used_vpn", "ip_country_mismatch", "billing_shipping_mismatch", "is_ai_generated_scam_attempt"]
nflag = tr[B6].astype(int).sum(1).values + (tr.cvv_retry_count > 0).values + (tr.prior_disputes > 0).values; clear = nflag == 0
v, r = tr.velocity_score.values, tr.merchant_risk_score.values
zone = (r < 13.1) | (clear & (v <= 4.1) & (r <= 33.8)) | (clear & (v <= 6.0) & (r <= 25.0))
comps = [L(np.load("oof/stack_v32_oof.npy")), L(pd.read_csv("ext/sameer2/oof.csv").nested_winner.values), L(np.load("ext/gstack/wide_lm_stack_nested.npy")), L(np.load("oof/gcv_replay_oof.npy"))]
s = sum(w * c for w, c in zip((.125, .125, .25, .5), comps)); s[zone] = s.min() - 10; B = fm(s); print(f"v36a-base OOF {B.mean():.5f}", flush=True)
fold = np.zeros(n, int)
for k, (_, b) in enumerate(F): fold[b] = k
dq = lambda x, a: np.searchsorted(np.quantile(x[a], np.linspace(0.1, 0.9, 9)), x)   # decile index using fitting rows' edges
cellA = pd.factorize(tr.auth_method.astype(str) + "|" + tr.channel.astype(str))[0]
def run(tag, make_mask, mode, delta=None):
    s2 = s.copy(); tot_rows = 0; tot_fr = 0
    for k, (a, b) in enumerate(F):
        m = make_mask(a)                      # boolean over all rows, decided from rows a only
        m_b = np.zeros(n, bool); m_b[b] = m[b]; tot_rows += m_b.sum(); tot_fr += int(y[m_b].sum())
        if mode == "bottom": s2[m_b] = s.min() - 10
        elif mode == "top": s2[m_b] = s.max() + 10
        else: s2[m_b] = s2[m_b] - delta
    r_ = fm(s2); print(f"{tag:46s} held-out rows {tot_rows:6d} frauds {tot_fr:4d} -> {(r_.mean()-B.mean())*1e5:+6.2f}e-5 ({sum(r_ > B)}/5)", flush=True)
def r1(a):
    dv, dr = dq(v, a), dq(r, a); key = cellA * 100 + dv * 10 + dr; m = np.zeros(n, bool)
    A = np.zeros(n, bool); A[a] = True; ok = A & clear & ~zone
    st = pd.DataFrame({"k": key[ok], "y": y[ok]}).groupby("k").y.agg(["size", "sum"]); good = st.index[(st["sum"] == 0) & (st["size"] >= 300)]
    return clear & ~zone & np.isin(key, good)
def r2(a):
    dv, dr = dq(v, a), dq(r, a); key = np.minimum(nflag, 4) * 10000 + pd.factorize(tr.auth_method)[0] * 100 + dv * 10 + dr
    A = np.zeros(n, bool); A[a] = True
    st = pd.DataFrame({"k": key[A], "y": y[A]}).groupby("k").y.agg(["size", "mean"]); good = st.index[(st["mean"] >= 0.5) & (st["size"] >= 100)]
    return np.isin(key, good)
def r3(a):
    dv, dr = dq(v, a), dq(r, a); key = dv * 10 + dr; A = np.zeros(n, bool); A[a] = True; ok = A & clear & ~zone
    st = pd.DataFrame({"k": key[ok], "y": y[ok]}).groupby("k").y.agg(["size", "mean"]); good = st.index[(st["mean"] <= 0.001) & (st["size"] >= 1000)]
    return clear & ~zone & np.isin(key, good)
run("R1 extra zero-fraud boxes (auth x channel cells)", r1, "bottom")
run("R2 near-certain fraud boxes -> top", r2, "top")
for d in (0.5, 1.0, 2.0): run(f"R3 soft near-zero cells, minus {d}", r3, "soft", d)
