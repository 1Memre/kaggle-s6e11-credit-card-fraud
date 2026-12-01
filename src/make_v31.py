"""Public-track variants around v29e (step E + smoothing, 0.95495):
v31a = step D + smoothing (step D had the strongest CV support: nested +7.8, 5/5).
v31b = smooth(0.5 L(step E) + 0.5 L(cv_led))  (adds goodpjw's CV-led file).
v31c = v29e + a third smoothing key distance_from_home_km (lambda 0.05; key-scaling screen estimated +1.8e-5 on test)."""
import numpy as np, pandas as pd
from scipy.stats import rankdata, spearmanr
lg = lambda r: np.log(r / (1 - r)); L = lambda v: lg((rankdata(v) - 0.5) / len(v))
te = pd.read_csv("data/test.csv", dtype=str); ids = te.id.astype(int).values
load = lambda p: pd.read_csv(p).set_index("id").loc[ids].is_fraud.values
D, E, CVL, v29e = load("ext/gboard/submission_step_d.csv"), load("ext/gboard/submission_step_e.csv"), load("ext/gboard/submission_cv_led.csv"), load("subs/v29e.csv")
def sm(s, key, lam, k=1):
    g = pd.factorize(key)[0]; cnt = np.bincount(g); sw = np.bincount(g, weights=s)
    me = np.where(cnt[g] > 1, (sw[g] - s) / np.maximum(cnt[g] - 1, 1), s); return s + lam * (cnt[g] - 1) / (cnt[g] - 1 + k) * (me - s)
smooth = lambda s: sm(sm(s, te["hours_since_last_txn"], 0.1), te["account_balance_usd"].str.split(".").str[0], 0.1)
out = {"v31a": smooth(L(D)), "v31b": smooth(0.5 * L(E) + 0.5 * L(CVL)), "v31c": sm(smooth(L(E)), te["distance_from_home_km"], 0.05)}
for nm, s in out.items():
    pd.DataFrame({"id": ids, "is_fraud": 1 / (1 + np.exp(-s))}).to_csv(f"subs/{nm}.csv", index=False)
    print(nm, "spearman vs v29e %.6f" % spearmanr(s, v29e).correlation)
