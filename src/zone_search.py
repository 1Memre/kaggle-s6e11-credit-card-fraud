"""Search for NEW zero-fraud zones (beyond z1-z4): base subset (all / clear-flag rows) x pair of numeric features x direction.
For each t1 quantile: region = f1 on its side of t1, then f2 strictly below the first fraud's f2 -> zero fraud on train.
Rank by new rows (outside existing zones); then check AUC gain on v32 mix OOF and a nested (4-fold fit, 5th apply) version."""
import itertools, numpy as np, pandas as pd
src = open("src/nbr_smooth.py").read().split("S0 = St(")[0]; exec(src)
tr = pd.read_csv("data/train.csv")
B6 = ["is_foreign_transaction", "is_new_merchant", "used_vpn", "ip_country_mismatch", "billing_shipping_mismatch", "is_ai_generated_scam_attempt"]
nflag = tr[B6].astype(int).sum(axis=1) + (tr.cvv_retry_count > 0) + (tr.prior_disputes > 0)
v, r = tr.velocity_score, tr.merchant_risk_score; clear = nflag == 0
allz = ((r < 13.1) | (clear & (v <= 4.1) & (r <= 33.8)) | (clear & (v <= 6.0) & (r <= 25.0))).values
NUM = ["amount_usd","hours_since_last_txn","txn_count_last_24h","distance_from_home_km","card_age_months","customer_age","account_balance_usd","velocity_score","time_of_day_hour","merchant_risk_score"]
X = {c: tr[c].values.astype(float) for c in NUM}
print("fraud rate", y.mean().round(4), "rows", n, "existing zone rows", allz.sum(), flush=True)
def region(mask_base, f1, d1, t1, f2, d2, yy):
    a = mask_base & (d1 * X[f1] <= d1 * t1)
    fr = a & (yy == 1)
    if fr.sum() == 0: return a
    t2 = (d2 * X[f2][fr]).min(); return a & (d2 * X[f2] < t2)
cands = []
for bname, base in [("all", np.ones(n, bool)), ("clear", clear.values), ("le1flag", (nflag <= 1).values)]:
    for f1, f2 in itertools.permutations(NUM, 2):
        for d1, d2 in itertools.product((1, -1), repeat=2):
            for q in np.linspace(.05, .95, 19):
                t1 = np.quantile(X[f1][base], q if d1 == 1 else 1 - q)
                m = region(base, f1, d1, t1, f2, d2, y)
                new = int((m & ~allz).sum())
                if new >= 300: cands.append((new, bname, f1, d1, t1, f2, d2))
cands.sort(reverse=True); print("candidates", len(cands), flush=True)
comps = [L(np.load("oof/stack_v32_oof.npy")), L(pd.read_csv("ext/sameer2/oof.csv").nested_winner.values), L(np.load("ext/gstack/wide_lm_stack_nested.npy")), L(np.load("oof/gcv_replay_oof.npy"))]
s = sum(w * c for w, c in zip((.125, .125, .25, .5), comps)); s0 = s.copy(); s0[allz] = s.min() - 10; B = fm(s0)
print(f"mix+zones OOF {B.mean():.6f}", flush=True)
seen = set()
for new, bname, f1, d1, t1, f2, d2 in cands[:400]:
    key = (bname, f1, d1, f2, d2)
    if key in seen: continue
    seen.add(key)
    base = {"all": np.ones(n, bool), "clear": clear.values, "le1flag": (nflag <= 1).values}[bname]
    m = region(base, f1, d1, t1, f2, d2, y)
    s2 = s0.copy(); s2[m & ~allz] = s.min() - 10; g = fm(s2) - B
    # nested: refit t2 on 4 folds (t1 fixed by quantile on those folds), apply to held-out
    nd = []
    for a, b in F:
        tr_m = np.zeros(n, bool); tr_m[a] = True
        t1n = np.quantile(X[f1][base & tr_m], np.mean(base[a] & (d1 * X[f1][a] <= d1 * t1)) / max(base[a].mean(), 1e-9) if d1 == 1 else 1 - np.mean(base[a] & (d1 * X[f1][a] <= d1 * t1)) / max(base[a].mean(), 1e-9))
        yy = y.copy(); yy[b] = 0
        mn = region(base & tr_m, f1, d1, t1n, f2, d2, yy)
        a1 = base & (d1 * X[f1] <= d1 * t1n); fr = a1 & tr_m & (y == 1)
        t2 = (d2 * X[f2][fr]).min() if fr.sum() else np.inf
        mh = np.zeros(n, bool); mh[b] = (a1 & (d2 * X[f2] < t2))[b]
        s3 = s0.copy(); s3[mh & ~allz] = s.min() - 10
        nd.append(roc_auc_score(y[b], s3[b]) - roc_auc_score(y[b], s0[b]))
    nd = np.array(nd)
    print(f"{bname:7s} {f1}{'<=' if d1==1 else '>='}{t1:.3g} & {f2}{'<' if d2==1 else '>'}edge  new {new:6d}  in-sample {g.mean()*1e5:+.2f}e-5 ({(g>0).sum()}/5)  nested {nd.mean()*1e5:+.2f}e-5 ({(nd>0).sum()}/5)", flush=True)
    if len(seen) >= 25: break
