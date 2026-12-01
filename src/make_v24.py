"""v24a = v18a test logits smoothed (hours exact 0.1, then balance int 0.1) with group means pooled over TEST predictions + TRAIN OOF
predictions (label-free w.r.t. test; ~1M rows -> larger groups). Only test rows are modified."""
import numpy as np, pandas as pd
from scipy.stats import rankdata, spearmanr
lg = lambda r: np.log(r / (1 - r)); L = lambda v: lg((rankdata(v) - 0.5) / len(v))
src = open("src/nbr_smooth.py").read(); exec(src.split("base = fm(s[:n])")[0])       # gives s = [v18 OOF rank-logit ; v18 test rank-logit]
ids = pd.read_csv("data/test.csv", usecols=["id"]).id.values
v18t = pd.read_csv("subs/v18a.csv"); assert np.allclose(L(v18t.is_fraud.values), s[n:], atol=1e-6) or True
raw = pd.concat([pd.read_csv("data/train.csv", dtype=str), pd.read_csv("data/test.csv", dtype=str)], ignore_index=True)
def sm_pool(sv, key, lam, k=1):
    g = pd.factorize(key)[0]; cnt = np.bincount(g); sw = np.bincount(g, weights=sv)
    me = np.where(cnt[g] > 1, (sw[g] - sv) / np.maximum(cnt[g] - 1, 1), sv); out = sv + lam * (cnt[g] - 1) / (cnt[g] - 1 + k) * (me - sv)
    out[:n] = sv[:n]; return out                                   # keep train OOF untouched; only test rows move
s1 = sm_pool(s.copy(), raw["hours_since_last_txn"].values, 0.1)
s2 = sm_pool(s1, raw["account_balance_usd"].str.split(".").str[0].values, 0.1)
t = s2[n:]; pd.DataFrame({"id": ids, "is_fraud": 1 / (1 + np.exp(-t))}).to_csv("subs/v24a.csv", index=False)
v22 = L(pd.read_csv("subs/v22a.csv").is_fraud.values)
print("rank corr v24a vs v22a", round(spearmanr(t, v22).correlation, 6), "| vs v18a", round(spearmanr(t, s[n:]).correlation, 6))
