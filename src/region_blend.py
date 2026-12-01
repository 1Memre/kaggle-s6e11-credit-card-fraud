"""30 Nov: region-dependent blending — AUC is decided where frauds and legit rows overlap (upper part of the ranking).
Use v76 weights below a score cutoff and different stack/gcv/Wall weights above it; nested selection of (cutoff, weights)."""
import numpy as np, pandas as pd, itertools
exec(open("src/cmp_73_74.py").read().split("S = lgr(")[0])
SA = lgr(np.load("oof/stack_combo_all_oof.npy"))
mix = lambda a, b, ww: (1 - ww) * lgr(a * SA + b * C["sam2"] + (1 - a - b) * C["gcv"]) + ww * C["wall"]
P76 = mix(.4, .1, .15); ref = fm(zf(rec(P76))); print("v76a", ref.mean().round(6), flush=True)
pct = rankdata(P76) / n
alts = [(a, b, ww) for a in [.3, .5, .6] for b in [0, .1] for ww in [.1, .15, .25]]
grid = [(q, al) for q in [.8, .9, .95] for al in alts]
A = []
for q, al in grid:
    top = pct > q; s = P76.copy(); alt = mix(*al)
    # align scales: shift alt so that at the cutoff both agree (keeps monotone stitching)
    thr = np.quantile(P76, q); off = thr - np.quantile(alt, q); s[top] = np.maximum(alt[top] + off, thr)
    A.append(fm(zf(rec(s))))
A = np.array(A); nest = np.array([A[np.argmax(np.delete(A, f, 1).mean(1)), f] for f in range(5)]); bi = int(np.argmax(A.mean(1)))
print("in-sample best", grid[bi], f"{(A[bi].mean()-ref.mean())*1e5:+.2f}", "| nested", f"{(nest.mean()-ref.mean())*1e5:+.2f} ({(nest>ref).sum()}/5)", np.round((nest-ref)*1e5,1), flush=True)
