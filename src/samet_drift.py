import numpy as np, pandas as pd
from scipy.stats import spearmanr
so, st = np.load("oof/stack_v32_oof.npy"), np.load("oof/stack_v32_test.npy")
ok = pd.read_csv("cache/samet_ok.csv").iloc[:, 0].tolist(); r = []
for k in ok:
    o = np.load(f"ext/samet/oof_{k}.npy"); t = np.load(f"ext/samet/test_{k}.npy")
    r.append((k, (1 - spearmanr(t, st).correlation) / (1 - spearmanr(o, so).correlation)))
r = pd.DataFrame(r, columns=["m", "ratio"]).sort_values("ratio"); print(r.ratio.describe().round(2).to_dict()); print(r.tail(8).to_string())
