"""Label-free diagnostics: is there structure inside TEST that train lacks? (1) id-order autocorrelation of predictions,
(2) per hours-value group: spread of test-group mean prediction vs train-group mean prediction (beyond sampling noise)."""
import numpy as np, pandas as pd
from scipy.stats import rankdata, spearmanr
lg = lambda r: np.log(r / (1 - r)); L = lambda v: lg((rankdata(v) - 0.5) / len(v))
src = open("src/nbr_smooth.py").read(); exec(src.split("base = fm(s[:n])")[0])     # s = [v18 OOF ; v18 test], rank-logits
tr = pd.read_csv("data/train.csv", dtype=str); te = pd.read_csv("data/test.csv", dtype=str)
so, stt = s[:n], s[n:]
oi, ti = np.argsort(tr.id.astype(int).values), np.argsort(te.id.astype(int).values)
for lag in (1, 2, 5, 50):
    a = spearmanr(so[oi][:-lag], so[oi][lag:]).correlation; b = spearmanr(stt[ti][:-lag], stt[ti][lag:]).correlation
    print(f"id-order autocorr lag {lag:3d}: train OOF {a:+.4f}   test {b:+.4f}")
for col in ["hours_since_last_txn", "account_balance_usd"]:
    kt = tr[col] if col != "account_balance_usd" else tr[col].str.split(".").str[0]
    ks = te[col] if col != "account_balance_usd" else te[col].str.split(".").str[0]
    mo = pd.Series(so).groupby(kt.values).agg(["mean", "count"]); mt = pd.Series(stt).groupby(ks.values).agg(["mean", "count"])
    j = mo.join(mt, lsuffix="_tr", rsuffix="_te").dropna(); j = j[(j.count_tr >= 20) & (j.count_te >= 20)]
    print(f"{col}: {len(j)} common groups; corr(train-group mean, test-group mean) = {np.corrcoef(j.mean_tr, j.mean_te)[0,1]:.4f}")
