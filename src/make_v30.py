"""v30: small variations around v29e (step E + smoothing, public 0.95495). Public scores: v29e (0% ours) 0.95495, v29b (50% ours) 0.95463.
v30a = 15% of our CV-best mix (v28n) + 85% step E, then smoothing (a small dose of our different stack).
v30b = step E with smoothing lambda 0.15 (test pool is larger than a CV fold; lambda 0.15 was equal to 0.1 on v18 base)."""
import numpy as np, pandas as pd
from scipy.stats import rankdata, spearmanr
lg = lambda r: np.log(r / (1 - r)); L = lambda v: lg((rankdata(v) - 0.5) / len(v))
te = pd.read_csv("data/test.csv", dtype=str); ids = te.id.astype(int).values
load = lambda p: pd.read_csv(p).set_index("id").loc[ids].is_fraud.values
v28n, E, v29e = load("subs/v28n.csv"), load("ext/gboard/submission_step_e.csv"), load("subs/v29e.csv")
def sm(s, key, lam, k=1):
    g = pd.factorize(key)[0]; cnt = np.bincount(g); sw = np.bincount(g, weights=s)
    me = np.where(cnt[g] > 1, (sw[g] - s) / np.maximum(cnt[g] - 1, 1), s); return s + lam * (cnt[g] - 1) / (cnt[g] - 1 + k) * (me - s)
smooth = lambda s, l=0.1: sm(sm(s, te["hours_since_last_txn"], l), te["account_balance_usd"].str.split(".").str[0], l)
for nm, s in [("v30a", smooth(0.15 * L(v28n) + 0.85 * L(E))), ("v30b", smooth(L(E), 0.15))]:
    pd.DataFrame({"id": ids, "is_fraud": 1 / (1 + np.exp(-s))}).to_csv(f"subs/{nm}.csv", index=False)
    print(nm, "spearman vs v29e %.6f" % spearmanr(s, v29e).correlation)
