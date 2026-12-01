"""v29: combine our CV-best mix (v28n, unsmoothed) with goodpjw's CV-supported board files (step D 0.95482, step E 0.95487),
in logit-rank space, then the v22 test smoothing. Also the board files + smoothing alone."""
import numpy as np, pandas as pd
from scipy.stats import rankdata, spearmanr
lg = lambda r: np.log(r / (1 - r)); L = lambda v: lg((rankdata(v) - 0.5) / len(v))
te = pd.read_csv("data/test.csv", dtype=str); ids = te.id.astype(int).values
def load(p):
    d = pd.read_csv(p); d = d.set_index("id").loc[ids]; return d.is_fraud.values
v28n, v28a, v18 = load("subs/v28n.csv"), load("subs/v28a.csv"), load("subs/v18a.csv")
D, E, CVL = load("ext/gboard/submission_step_d.csv"), load("ext/gboard/submission_step_e.csv"), load("ext/gboard/submission_cv_led.csv")
for nm, v in [("stepD", D), ("stepE", E), ("cv_led", CVL), ("v18a", v18)]: print(f"spearman v28n vs {nm}: {spearmanr(v28n, v).correlation:.5f}")
print("stepD vs stepE", round(spearmanr(D, E).correlation, 6), "| cv_led vs stepD", round(spearmanr(CVL, D).correlation, 6))
def sm(s, key, lam, k=1):
    g = pd.factorize(key)[0]; cnt = np.bincount(g); sw = np.bincount(g, weights=s)
    me = np.where(cnt[g] > 1, (sw[g] - s) / np.maximum(cnt[g] - 1, 1), s); return s + lam * (cnt[g] - 1) / (cnt[g] - 1 + k) * (me - s)
smooth = lambda s: sm(sm(s, te["hours_since_last_txn"], 0.1), te["account_balance_usd"].str.split(".").str[0], 0.1)
out = {"v29a": smooth(0.5 * L(v28n) + 0.5 * L(D)), "v29b": smooth(0.5 * L(v28n) + 0.5 * L(E)), "v29d": smooth(L(D)), "v29e": smooth(L(E))}
for nm, s in out.items():
    pd.DataFrame({"id": ids, "is_fraud": 1 / (1 + np.exp(-s))}).to_csv(f"subs/{nm}.csv", index=False)
    print(nm, "spearman vs v28a %.5f | vs stepD %.5f | vs stepE %.5f" % (spearmanr(s, v28a).correlation, spearmanr(s, D).correlation, spearmanr(s, E).correlation))
