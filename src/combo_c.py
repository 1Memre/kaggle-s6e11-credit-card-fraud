"""29 Nov: (a) stack regularization C sweep for the 'all' (301 col) and 'nndv' (256) combo stacks; (b) fine weight grid with gcv FIXED 0.5."""
import numpy as np, pandas as pd, itertools
src = open("src/combo_all.py").read().split('for tag, cols_ in')[0]
exec(src)
res = {}
for tag, cols_ in [("nndv", [c_ for c_ in O.columns if not c_.startswith("sm_")]), ("all", list(O.columns))]:
    for Cc in [0.01, 0.02, 0.05]:
        oof = cv(O[cols_].values, C=Cc); res[(tag, Cc)] = oof
        print(f"[{tag}] C={Cc} stack {fm(oof).mean():.6f}", flush=True); np.save(f"oof/stack_combo_{tag}_C{Cc}_oof.npy", oof)
