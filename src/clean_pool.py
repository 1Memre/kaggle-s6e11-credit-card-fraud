"""Does the smoothing gain on the CLEAN (honest) stack grow with neighbour pool size? If yes, the test pool (2.1x fold) can explain public +0.00016."""
import numpy as np, pandas as pd
src = open("src/lam_scaling.py").read(); exec(src.split("lams = ")[0])
s_cl = np.load("cache/s_clean_oof.npy"); base = fm(s_cl)
for rep in range(3):
    rng = np.random.default_rng(rep)
    for q in (0.25, 0.5, 1.0):
        pool = rng.random(n) < q if q < 1 else np.ones(n, bool)
        r = [(fm(smooth_pool(smooth_pool(s_cl, H, l, pool), B, l, pool)), l) for l in (0.05, 0.1, 0.15)]
        print(f"rep {rep} pool {q}: " + "  ".join(f"lam{l}: {(f.mean()-base.mean())*1e5:+5.1f} ({sum(f > base)}/5)" for f, l in r), flush=True)
    if True: pass
