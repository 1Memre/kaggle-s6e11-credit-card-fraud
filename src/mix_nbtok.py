import numpy as np, pandas as pd
exec(open("src/cv_ideas29.py").read().split("K = list(C)")[0])
mixf = .125 * C["st"] + .125 * C["sam2"] + .25 * C["g12"] + .5 * C["gcv"]; base = lgr(.7 * lgr(mixf) + .3 * C["wall"]); ref = fz(base)
for nm in ["nbtokw", "nbtok"]:
    v_ = lgr(np.load(f"oof/{nm}_oof.npy")); W = [0, .02, .04, .06, .1]
    A = np.array([fz((1 - w) * base + w * v_) for w in W]); nest = np.array([A[np.argmax(np.delete(A, f, 1).mean(1)), f] for f in range(5)])
    print(nm, " ".join(f"{w}:{(r.mean()-ref.mean())*1e5:+.2f}({(r>ref).sum()})" for w, r in zip(W, A)), "| nested", f"{(nest.mean()-ref.mean())*1e5:+.2f} ({(nest>ref).sum()}/5)")
