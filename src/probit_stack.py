"""29 Nov: Samet-style member transform on our 'all' combo stack (301 cols): probit-rank members + near-duplicate removal (|corr|>=0.9995)."""
import numpy as np, pandas as pd
from scipy.stats import norm
exec(open("src/combo_all.py").read().split('exec("tr = pd.read_csv')[0])
P = O.apply(lambda s_: pd.Series(norm.ppf((rankdata(s_.values) - .5) / len(s_)), index=s_.index))
base = fm(np.load("oof/stack_combo_all_oof.npy")); print("current (logit members) all-stack", base.mean().round(6), flush=True)
oofp = cv(P.values); r1 = fm(oofp); print(f"probit-rank members: {r1.mean():.6f} ({(r1.mean()-base.mean())*1e5:+.2f}, {(r1>base).sum()}/5)", flush=True)
cm = np.corrcoef(P.values.T); keep = []
for i in range(cm.shape[0]):
    if all(abs(cm[i, j]) < 0.9995 for j in keep): keep.append(i)
print("dedup keeps", len(keep), "of", P.shape[1], flush=True)
oofd = cv(P.values[:, keep]); r2 = fm(oofd); print(f"probit + dedup: {r2.mean():.6f} ({(r2.mean()-base.mean())*1e5:+.2f}, {(r2>base).sum()}/5)", flush=True)
np.save("oof/stack_combo_probit_oof.npy", oofp)
