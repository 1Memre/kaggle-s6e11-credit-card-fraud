"""29 Nov: fine checks on the v76a recipe: smoothing lambdas (nested), zones on/off/expanded, 10% slot (sameer2 / goodpjw / split), Wall 0.1-0.2."""
import numpy as np, pandas as pd, itertools
exec(open("src/cmp_73_74.py").read().split("S = lgr(")[0])
SA = lgr(np.load("oof/stack_combo_all_oof.npy"))
KH, KB, KD = raw.hours_since_last_txn.values, raw.account_balance_usd.str.split(".").str[0].values, raw.distance_from_home_km.values
pre = lambda a, b, c, ww: (1 - ww) * lgr(a * SA + b * C["sam2"] + c * C["g12"] + .5 * C["gcv"]) + ww * C["wall"]
P76 = pre(.4, .1, 0, .15); ref = fm(zf(rec(P76))); print("v76a full recipe", ref.mean().round(6), flush=True)
# zones
nz = fm(rec(P76)); print(f"no zones {(nz.mean()-ref.mean())*1e5:+.2f}", flush=True)
# smoothing grid
L3 = [.05, .1, .15]; grid = list(itertools.product(L3, L3, [0, .05, .1]))
A = np.array([fm(zf(smooth(smooth(smooth(P76, KH, a), KB, b), KD, c))) for a, b, c in grid]); nest = np.array([A[np.argmax(np.delete(A, f, 1).mean(1)), f] for f in range(5)])
print("smoothing nested", f"{(nest.mean()-ref.mean())*1e5:+.2f} ({(nest>ref).sum()}/5)", "picks", [grid[int(np.argmax(np.delete(A, f, 1).mean(1)))] for f in range(5)], flush=True)
# slot + wall
for nm, (b, c) in {"sam2 .1": (.1, 0), "g12 .1": (0, .1), "split .05/.05": (.05, .05), "none (stack .5)": (0, 0)}.items():
    for ww in [.1, .15, .2]:
        a = .5 - b - c; r_ = fm(zf(rec(pre(a, b, c, ww)))); print(f"  {nm:16s} Wall {ww}: {(r_.mean()-ref.mean())*1e5:+.2f} ({(r_>ref).sum()}/5)", flush=True)
