"""Diagnose: does a stack change help only through its interaction with gcv (replay OOF suspected optimistic)? Evaluate in 3 mixes."""
import numpy as np
exec(open("src/ts_eval30.py").read().split("V = {")[0])
S1 = lgr(np.load("oof/stack_combo_all_oof.npy"))
STK = {"v76 (C.03)": S1, "v84 two-stage": np.load("cache/ts/q0.7_C0.03.npy"), "v85 C1": np.load("cache/ts/q0.0_C1.0.npy"),
       "C0.3": np.load("cache/ts/q0.0_C0.3.npy"), "ts q0.5 C1": np.load("cache/ts/q0.5_C1.0.npy")}
MIX = {"stack only": lambda s: zf(rec(lgr(s))),
       "no gcv": lambda s: zf(rec(.85 * lgr(.8 * lgr(s) + .2 * C["sam2"]) + .15 * C["wall"])),
       "gcv only (no stack)": None,
       "full": lambda s: zf(rec(.85 * lgr(.4 * lgr(s) + .1 * C["sam2"] + .5 * C["gcv"]) + .15 * C["wall"]))}
for mn, f in MIX.items():
    if f is None: continue
    b = fm(f(S1))
    print(f"--- {mn}: base {b.mean():.6f}")
    for k, s in STK.items():
        r = fm(f(s)); print(f"   {k}: {(r.mean()-b.mean())*1e5:+.2f} ({(r>b).sum()}/5) {np.round((r-b)*1e5,1)}", flush=True)
from scipy.stats import spearmanr
g = C["gcv"]
for k, s in STK.items(): print(k, "corr with gcv", round(spearmanr(s, g).correlation, 5), " with wall", round(spearmanr(s, C['wall']).correlation, 5))
