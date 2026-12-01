import numpy as np, pandas as pd, itertools
exec(open("src/cv_ideas29.py").read().split("K = list(C)")[0])
ref = fz(.7 * lgr(.125 * C["st"] + .125 * C["sam2"] + .25 * C["g12"] + .5 * C["gcv"]) + .3 * C["wall"])
v74 = fz(.8 * lgr(.375 * lgr(np.load("oof/stack_combo_nndv_oof.npy")) + .125 * C["sam2"] + .5 * C["gcv"]) + .2 * C["wall"])
print("v74 recipe", f"{(v74.mean()-ref.mean())*1e5:+.2f}")
for tag in ["nndv", "all"]:
    s = lgr(np.load(f"oof/stack_combo_{tag}_oof.npy"))
    for gw in [.4, .5]:
        grid = [(a, b, ww) for a in [.3, .375, .45, .5, .6] for b in [0, .0625, .125] if a + b <= 1 - gw for ww in [.1, .15, .2, .25]]
        A = np.array([fz((1 - ww) * lgr(a * s + b * C["sam2"] + (1 - gw - a - b) * C["g12"] + gw * C["gcv"]) + ww * C["wall"]) for a, b, ww in grid])
        nest = np.array([A[np.argmax(np.delete(A, f, 1).mean(1)), f] for f in range(5)]); bi = int(np.argmax(A.mean(1)))
        print(f"{tag} gcv={gw}: best {grid[bi]} {(A[bi].mean()-ref.mean())*1e5:+.2f} | nested {(nest.mean()-ref.mean())*1e5:+.2f} ({(nest>ref).sum()}/5) vs v74 {(nest.mean()-v74.mean())*1e5:+.2f} picks {[grid[int(np.argmax(np.delete(A, f, 1).mean(1)))] for f in range(5)]}", flush=True)
