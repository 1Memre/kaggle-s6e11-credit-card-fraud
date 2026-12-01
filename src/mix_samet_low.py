"""29 Nov: Samet strict (45, no distill) / ok (47) stack swapped into v68a recipe at the ORIGINAL stack weight (0.125) and 0.25."""
import numpy as np, pandas as pd
exec(open("src/cv_ideas29.py").read().split("K = list(C)")[0])
mixf = lambda st, ws=.125: ws * st + (1 - ws) * (.125 / .875 * C["sam2"] + .25 / .875 * C["g12"] + .5 / .875 * C["gcv"])
ref = fz(.7 * lgr(mixf(C["st"])) + .3 * C["wall"]); print("v68 recipe", ref.mean().round(6))
for tag in ["strict", "ok"]:
    s = lgr(np.load(f"oof/stack_v69{tag}_oof.npy"))
    for ws in [.125, .25]:
        r_ = fz(.7 * lgr(mixf(s, ws)) + .3 * C["wall"]); print(f"{tag} ws={ws}: {r_.mean():.6f} {(r_.mean()-ref.mean())*1e5:+.2f}e-5 ({(r_>ref).sum()}/5) {np.round((r_-ref)*1e5,1)}")
