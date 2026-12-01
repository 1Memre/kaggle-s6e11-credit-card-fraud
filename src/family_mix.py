import numpy as np, pandas as pd
exec(open("src/cmp_73_74.py").read().split("S = lgr(")[0])
SA = lgr(np.load("oof/stack_combo_all_oof.npy"))
P76 = .85 * lgr(.4 * SA + .1 * C["sam2"] + .5 * C["gcv"]) + .15 * C["wall"]; ref = fm(zf(rec(P76))); print("v76a", ref.mean().round(6))
for nm in ["lm", "nn", "tree"]:
    f_ = lgr(np.load(f"oof/fam_{nm}_oof.npy")); W = [0, .03, .06, .1, .15]
    A = np.array([fm(zf(rec((1 - w) * lgr(P76) + w * f_))) for w in W]); nest = np.array([A[np.argmax(np.delete(A, k, 1).mean(1)), k] for k in range(5)])
    print(nm, " ".join(f"{w}:{(r.mean()-ref.mean())*1e5:+.2f}({(r>ref).sum()})" for w, r in zip(W, A)), "| nested", f"{(nest.mean()-ref.mean())*1e5:+.2f} ({(nest>ref).sum()}/5)")
