"""30 Nov: v79b = v78b + expanded zero-fraud zone (2,629 extra test rows; in v78b they sit at 5.8-10.6 pct) also to the bottom.
Same move gave +2 on the CV track (v36a -> v66a)."""
import numpy as np, pandas as pd
from scipy.stats import rankdata, spearmanr
exec(open("src/make_v68.py").read().split("Wt = lgr(")[0])
p = pd.read_csv("subs/v78b.csv").set_index("id").loc[ids].is_fraud.values; s = np.log(np.clip(p, 1e-12, 1 - 1e-12) / (1 - np.clip(p, 1e-12, 1 - 1e-12)))
s2 = s.copy(); s2[zall] = s[~zall].min() - 10 + rankdata(s[zall]) / zall.sum()
pd.DataFrame({"id": ids, "is_fraud": 1 / (1 + np.exp(-s2))}).to_csv("subs/v79b.csv", index=False)
print("v79b vs v78b 1-rho", 1 - spearmanr(s, s2).correlation)
