"""Public track around v31c (= step E + smoothing hours/balance 0.1 + distance 0.05; public 0.95496):
v33a = same recipe on 0.5 L(step D) + 0.5 L(step E)  (average of the two CV-supported board steps; less board-specific).
v33b = v31c + card_age_months smoothing lambda 0.05  (2nd-best key in the key-scaling screen, est. +1.4e-5 on test).
v33c = v31c-recipe on 0.9 L(step E) + 0.1 L(kirderf independent stack)  (kirderf OOF 0.95211, built on busya's 52 members).
CV track file: v32c = v32a + distance 0.05 (same extra key as v31c, applied to the CV-best mix)."""
import numpy as np, pandas as pd
from scipy.stats import rankdata, spearmanr
lg = lambda r: np.log(r / (1 - r)); L = lambda v: lg((rankdata(v) - 0.5) / len(v))
te = pd.read_csv("data/test.csv", dtype=str); ids = te.id.astype(int).values
load = lambda p: pd.read_csv(p).set_index("id").loc[ids].is_fraud.values
D, E, K, v31c, v32n = [load(p) for p in ["ext/gboard/submission_step_d.csv", "ext/gboard/submission_step_e.csv", "ext/kirderf/submission_stack.csv", "subs/v31c.csv", "subs/v32n.csv"]]
def sm(s, key, lam, k=1):
    g = pd.factorize(key)[0]; cnt = np.bincount(g); sw = np.bincount(g, weights=s)
    me = np.where(cnt[g] > 1, (sw[g] - s) / np.maximum(cnt[g] - 1, 1), s); return s + lam * (cnt[g] - 1) / (cnt[g] - 1 + k) * (me - s)
rec = lambda s: sm(sm(sm(s, te["hours_since_last_txn"], 0.1), te["account_balance_usd"].str.split(".").str[0], 0.1), te["distance_from_home_km"], 0.05)
out = {"v33a": rec(0.5 * L(D) + 0.5 * L(E)), "v33b": sm(rec(L(E)), te["card_age_months"], 0.05), "v33c": rec(0.9 * L(E) + 0.1 * L(K)), "v32c": rec(L(v32n))}
for nm, s in out.items():
    pd.DataFrame({"id": ids, "is_fraud": 1 / (1 + np.exp(-s))}).to_csv(f"subs/{nm}.csv", index=False)
    print(nm, "spearman vs v31c %.6f" % spearmanr(s, v31c).correlation)
