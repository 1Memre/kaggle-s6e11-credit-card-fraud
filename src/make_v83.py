"""v83b = v78b + zero-fraud pair cells (ahmednourallah recipe, our replication: <=-quantile pairs, >=750 train rows, 0 frauds) parked just above zones.
PUBLIC experiment only: nested CV says cells hurt (-221e-5); in-sample +21..+26 matches public +20."""
import numpy as np, pandas as pd
from scipy.stats import rankdata, spearmanr
ids = pd.read_csv("data/test.csv", usecols=["id"]).id.values
p = pd.read_csv("subs/v78b.csv").set_index("id").loc[ids].is_fraud.values; s = np.log(p / (1 - p))
cell = np.load("cache/cells750_test_mask.npy")
r = rankdata(s) / len(s); zone = r <= np.sort(r)[18440 - 1] + 1e-12   # v78b zone rows sit at the very bottom
new = cell & ~zone; print("cell rows", cell.sum(), "new (not in zone)", new.sum(), "their pct in v78b: median", np.median(r[new]).round(3))
s2 = s.copy(); lo = s[~(zone | new)].min(); s2[new] = lo - 5 + rankdata(s[new]) / new.sum()
s2[zone] = s2[new].min() - 5 + rankdata(s[zone]) / zone.sum()
pd.DataFrame({"id": ids, "is_fraud": 1 / (1 + np.exp(-s2))}).to_csv("subs/v83b.csv", index=False)
print("v83b vs v78b 1-spearman", 1 - spearmanr(s2, s).correlation)
