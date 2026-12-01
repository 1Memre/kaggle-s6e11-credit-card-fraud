"""Honest test of zone discovery: per fold, run the whole zone search on the other 4 folds only
(regions with 0 train frauds, >=1000 new rows, expected frauds under binned-calibrated stack >=15),
take the union of the top-K, apply to the held-out fold -> held-out frauds inside + AUC gain on mix+zones OOF."""
import itertools, sys, numpy as np, pandas as pd
src = open("src/nbr_smooth.py").read().split("S0 = St(")[0]; exec(src)
tr = pd.read_csv("data/train.csv")
B6 = ["is_foreign_transaction", "is_new_merchant", "used_vpn", "ip_country_mismatch", "billing_shipping_mismatch", "is_ai_generated_scam_attempt"]
nf = (tr[B6].astype(int).sum(axis=1) + (tr.cvv_retry_count > 0) + (tr.prior_disputes > 0)).values
v, r = tr.velocity_score.values, tr.merchant_risk_score.values; cl = nf == 0
allz = (r < 13.1) | (cl & (v <= 4.1) & (r <= 33.8)) | (cl & (v <= 6.0) & (r <= 25.0))
NUM = ["amount_usd","hours_since_last_txn","txn_count_last_24h","distance_from_home_km","card_age_months","customer_age","account_balance_usd","velocity_score","time_of_day_hour","merchant_risk_score"]
X = {c: tr[c].values.astype(float) for c in NUM}
BASES = {"all": np.ones(n, bool), "clear": cl, "le1": nf <= 1}
so = np.load("oof/stack_v32_oof.npy"); pct = pd.Series(so).rank(pct=True).values; bins = np.minimum((pct * 50).astype(int), 49)
comps = [L(so), L(pd.read_csv("ext/sameer2/oof.csv").nested_winner.values), L(np.load("ext/gstack/wide_lm_stack_nested.npy")), L(np.load("oof/gcv_replay_oof.npy"))]
s = sum(w * c for w, c in zip((.125, .125, .25, .5), comps)); s0 = s.copy(); s0[allz] = s.min() - 10
K = [int(k) for k in sys.argv[1:]] or [1, 3, 5, 10, 20]
out = {k: [] for k in K}
for fi, (a, b) in enumerate(F):
    tm = np.zeros(n, bool); tm[a] = True
    rate = np.array([y[tm & ~allz & (bins == i)].mean() for i in range(50)]); pexp = rate[bins]
    cands = []
    for bn, base in BASES.items():
        bt = base & tm
        for f1, f2 in itertools.permutations(NUM, 2):
            for d1, d2 in itertools.product((1, -1), repeat=2):
                for q in np.linspace(.05, .95, 19):
                    t1 = np.quantile(X[f1][bt], q)
                    A = base & (d1 * X[f1] <= d1 * t1); fr = A & tm & (y == 1)
                    if not fr.any(): continue
                    t2 = (d2 * X[f2][fr]).min(); m = A & (d2 * X[f2] < t2) & ~allz
                    mt = m & tm; nn = mt.sum()
                    if nn < 1000: continue
                    e = pexp[mt].sum()
                    if e >= 15: cands.append((e, m))
    cands.sort(key=lambda t: -t[0])
    for k in K:
        U = np.zeros(n, bool)
        for e, m in cands[:k]: U |= m
        hb = np.zeros(n, bool); hb[b] = True; H = U & hb
        s2 = s0.copy(); s2[H] = s.min() - 10
        g = roc_auc_score(y[b], s2[b]) - roc_auc_score(y[b], s0[b])
        out[k].append(g); print(f"fold {fi} K={k}: cands {len(cands)} held-out new rows {H.sum()} held-out frauds {int(y[H].sum())} (expected {pexp[H].sum():.1f}) AUC {g*1e5:+.2f}e-5", flush=True)
for k in K: o = np.array(out[k]); print(f"K={k}: mean {o.mean()*1e5:+.2f}e-5 ({(o>0).sum()}/5)")
