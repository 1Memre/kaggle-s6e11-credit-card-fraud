"""Out-of-the-box idea: label-free neighbour smoothing of the final prediction. Rows that share an exact value (or exact pair) of a
high-cardinality column are near-copies produced by the generator; average each row's v18a logit with the mean logit of the other
rows in its group (train OOF + test predictions together, labels never used): s' = s + lam * (group_mean_excl_self - s) * n/(n+k).
Scored on train OOF rows (fold-mean AUC) vs v18a."""
import sys, numpy as np, pandas as pd
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score
sys.path.insert(0, "src"); from features import folds
y = pd.read_csv("data/train.csv", usecols=["is_fraud"]).is_fraud.astype(int).values; F = folds(y); n = len(y)
lg = lambda r: np.log(r / (1 - r)); L = lambda v: lg((rankdata(v) - 0.5) / len(v)); fm = lambda s: np.array([roc_auc_score(y[b], s[b]) for _, b in F])
P = lambda o, t: (L(o), L(t)); St = lambda nm: P(np.load(f"oof/{nm}_oof.npy"), np.load(f"oof/{nm}_test.npy"))
S0 = St("stack_wide_plus_v3_mlm_qmap_q17_gp_gp2_qc_yk_nb_g26_C0.03")
sam2 = P(pd.read_csv("ext/sameer2/oof.csv").nested_winner.values, pd.read_csv("ext/sameer2/submission.csv").is_fraud.values)
g12 = P(np.load("ext/gstack/wide_lm_stack_nested.npy"), np.load("ext/gstack/wide_lm_stack_test.npy"))
gcv = P(np.load("oof/gcv_replay_oof.npy"), pd.read_csv("ext/gcv/submission_cv.csv").is_fraud.values)
v = [sum(w * p[i] for p, w in [(S0, .125), (sam2, .125), (g12, .25), (gcv, .5)]) for i in (0, 1)]
s = np.concatenate(v)                                         # train OOF then test, one logit scale (rank-logit per part)
base = fm(s[:n]); print("v18a", base.mean().round(5))
raw = pd.concat([pd.read_csv("data/train.csv", dtype=str), pd.read_csv("data/test.csv", dtype=str)], ignore_index=True)
keys = {c: raw[c] for c in ["account_balance_usd", "amount_usd", "distance_from_home_km", "hours_since_last_txn"]}
keys["amount+balance"] = raw["amount_usd"] + "|" + raw["account_balance_usd"]
keys["amount+hours"] = raw["amount_usd"] + "|" + raw["hours_since_last_txn"]
keys["balance+risk"] = raw["account_balance_usd"] + "|" + raw["merchant_risk_score"]
for kn, kv in keys.items():
    g = pd.factorize(kv)[0]; cnt = np.bincount(g); sm = np.bincount(g, weights=s)
    m = cnt[g] > 1; mean_ex = np.where(m, (sm[g] - s) / np.maximum(cnt[g] - 1, 1), s)
    res = []
    for lam in (0.05, 0.1, 0.2, 0.4):
        for k in (1, 5):
            sh = lam * (cnt[g] - 1) / (cnt[g] - 1 + k); s2 = s + sh * (mean_ex - s); f = fm(s2[:n]); res.append((f.mean(), lam, k, sum(f > base)))
    best = max(res); print(f"{kn:22s} rows in groups>1: {m[:n].mean():.3f}  best lam {best[1]} k {best[2]} -> {best[0]:.5f} (better {best[3]}/5)")

# HONEST version: a neighbour's prediction may have been made by a model that saw row i's label (other-fold OOF, test preds).
# Only same-fold train neighbours are label-safe for row i (their OOF models never saw fold f). Group by (key, fold).
print("--- honest: neighbours restricted to the same fold ---")
fold = np.zeros(n, int)
for k, (_, b) in enumerate(F): fold[b] = k
st = s[:n]
for kn, kv in keys.items():
    g = pd.factorize(kv[:n].astype(str) + "#" + pd.Series(fold).astype(str))[0]; cnt = np.bincount(g); sm = np.bincount(g, weights=st)
    mean_ex = np.where(cnt[g] > 1, (sm[g] - st) / np.maximum(cnt[g] - 1, 1), st); res = []
    for lam in (0.05, 0.1, 0.2, 0.4):
        for k in (1, 5):
            s2 = st + lam * (cnt[g] - 1) / (cnt[g] - 1 + k) * (mean_ex - st); f = fm(s2); res.append((f.mean(), lam, k, sum(f > base)))
    best = max(res); print(f"{kn:22s} best lam {best[1]} k {best[2]} -> {best[0]:.5f} (better {best[3]}/5)")

print("--- nested lam/k selection (same-fold neighbours), per key ---")
grid = [(lam, k) for lam in (0.0, 0.05, 0.1, 0.15, 0.2, 0.3) for k in (1, 5, 20)]
for kn in ["hours_since_last_txn", "distance_from_home_km", "account_balance_usd"]:
    g = pd.factorize(keys[kn][:n].astype(str) + "#" + pd.Series(fold).astype(str))[0]; cnt = np.bincount(g); sm = np.bincount(g, weights=st)
    mean_ex = np.where(cnt[g] > 1, (sm[g] - st) / np.maximum(cnt[g] - 1, 1), st)
    A = np.array([fm(st + lam * (cnt[g] - 1) / (cnt[g] - 1 + k) * (mean_ex - st)) for lam, k in grid])   # grid x 5
    nest = [A[np.argmax(np.delete(A, f, 1).mean(1)), f] for f in range(5)]
    picks = [grid[np.argmax(np.delete(A, f, 1).mean(1))] for f in range(5)]
    print(f"{kn:22s} nested {np.mean(nest):.5f} (v18a {base.mean():.5f}) better {sum(np.array(nest) > base)}/5 picks {picks}")
