import numpy as np, pandas as pd
exec(open("src/cv_ideas29.py").read().split("K = list(C)")[0])
def mixcv(stk, ws, ww):
    m = ws * stk + (1 - ws) * (.125 / .875 * C["sam2"] + .25 / .875 * C["g12"] + .5 / .875 * C["gcv"]); return fz((1 - ww) * lgr(m) + ww * C["wall"])
ref = mixcv(C["st"], .125, .3)
grid = [(ws, ww) for ws in [.125, .25, .375, .5] for ww in [.2, .3, .4]]
for tag in ["lmmlp", "base"]:
    s = lgr(np.load(f"oof/stack_v70{tag}_oof.npy")) if tag != "base" else C["st"]
    A = np.array([mixcv(s, *gw) for gw in grid])
    for gw, r_ in zip(grid, A): print(tag, gw, f"{(r_.mean()-ref.mean())*1e5:+.2f} ({(r_>ref).sum()}/5)")
    print(tag, "nested picks", [grid[int(np.argmax(np.delete(A, f, 1).mean(1)))] for f in range(5)])
