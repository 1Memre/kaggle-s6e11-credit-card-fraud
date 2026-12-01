"""29 Nov: hypothesis 'CV over-likes stack weight because gcv replay OOF is pessimistic'. Hold gcv's share FIXED (0.5 of mix, as v68a) and
move weight only between stack / sameer2 / gstack; Wall weight grid too. If the stack gain survives, it does not come from cutting gcv."""
import numpy as np, pandas as pd, itertools
exec(open("src/cv_ideas29.py").read().split("K = list(C)")[0])
ref = fz(.7 * lgr(.125 * C["st"] + .125 * C["sam2"] + .25 * C["g12"] + .5 * C["gcv"]) + .3 * C["wall"])
for tag in ["nndv", "all"]:
    s = lgr(np.load(f"oof/stack_combo_{tag}_oof.npy"))
    grid = [(a, b, ww) for a in [.125, .25, .375, .5] for b in [0, .0625, .125] if a + b <= .5 for ww in [.2, .3]]
    A = []
    for a, b, ww in grid:
        cc = .5 - a - b; m = a * s + b * C["sam2"] + cc * C["g12"] + .5 * C["gcv"]; A.append(fz((1 - ww) * lgr(m) + ww * C["wall"]))
    A = np.array(A); nest = np.array([A[np.argmax(np.delete(A, f, 1).mean(1)), f] for f in range(5)])
    print(tag, "gcv FIXED 0.5 | nested", f"{(nest.mean()-ref.mean())*1e5:+.2f} ({(nest>ref).sum()}/5)", np.round((nest-ref)*1e5, 1), "picks", [grid[int(np.argmax(np.delete(A, f, 1).mean(1)))] for f in range(5)], flush=True)
    for g_, r_ in zip(grid, A):
        if g_[2] == .2 or g_[0] == .125: print("   ", g_, f"{(r_.mean()-ref.mean())*1e5:+.2f} ({(r_>ref).sum()})")
