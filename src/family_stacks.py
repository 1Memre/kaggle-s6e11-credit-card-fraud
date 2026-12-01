"""29 Nov: hierarchical idea — separate stacks per model family (LM / NN / trees+GLM) from the 301-col pool; add them as small extra
components on top of v76a (full recipe), nested weight check."""
import numpy as np, pandas as pd, re
exec(open("src/combo_all.py").read().split('exec("tr = pd.read_csv')[0])
cols = list(O.columns)
lm = [c_ for c_ in cols if re.search(r"gpt|lm|mlm|megayak|masaya|token|tok", c_, re.I) and not re.search(r"glm|lgbm|lgb", c_, re.I)]
nn = [c_ for c_ in cols if re.search(r"mlp|tabm|resnet|nn_|jax|dcn|_fm|transformer|realmlp|plr", c_, re.I) and c_ not in lm]
tr_ = [c_ for c_ in cols if c_ not in lm and c_ not in nn]
print("families: lm", len(lm), "nn", len(nn), "trees/glm", len(tr_), "| lm:", lm[:12], flush=True)
FS = {}
for nm, cs in [("lm", lm), ("nn", nn), ("tree", tr_)]:
    FS[nm] = cv(O[cs].values); print(f"family stack {nm}: {fm(FS[nm]).mean():.6f}", flush=True); np.save(f"oof/fam_{nm}_oof.npy", FS[nm])
