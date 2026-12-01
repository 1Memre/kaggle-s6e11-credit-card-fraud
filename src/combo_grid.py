import numpy as np, pandas as pd
exec(open("src/cv_ideas29.py").read().split("K = list(C)")[0])
def mixcv(stk, ws, ww):
    m = ws * stk + (1 - ws) * (.125 / .875 * C["sam2"] + .25 / .875 * C["g12"] + .5 / .875 * C["gcv"]); return fz((1 - ww) * lgr(m) + ww * C["wall"])
ref = mixcv(C["st"], .125, .3); grid = [(ws, ww) for ws in [.125, .2, .25, .3, .375] for ww in [.2, .3, .4]]
for tag in ["nndv", "all"]:
    s = lgr(np.load(f"oof/stack_combo_{tag}_oof.npy")); A = np.array([mixcv(s, *g_) for g_ in grid])
    nest = np.array([A[np.argmax(np.delete(A, f, 1).mean(1)), f] for f in range(5)])
    print(tag, "nested", f"{(nest.mean()-ref.mean())*1e5:+.2f} ({(nest>ref).sum()}/5)", np.round((nest-ref)*1e5,1), "picks", [grid[int(np.argmax(np.delete(A, f, 1).mean(1)))] for f in range(5)])
    for g_, r_ in zip(grid, A): print("  ", g_, f"{(r_.mean()-ref.mean())*1e5:+.2f} ({(r_>ref).sum()})")
