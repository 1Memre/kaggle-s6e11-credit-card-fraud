"""29 Nov: keep v68a weights (stack 0.125, Wall 0.3) and add Davut's own LM / RealMLP / both as SMALL direct mix components; nested weight."""
import numpy as np, pandas as pd
exec(open("src/cv_ideas29.py").read().split("K = list(C)")[0])
ob = pd.read_csv("ext/davbank/oof_bank.csv").sort_values("id")
mixf = .125 * C["st"] + .125 * C["sam2"] + .25 * C["g12"] + .5 * C["gcv"]; base = lgr(.7 * lgr(mixf) + .3 * C["wall"]); ref = fz(base)
comps = {"lm": lgr(ob.lm_gpt2_seed2027.values), "mlp": lgr(ob.realmlp.values)}; comps["lm+mlp"] = lgr(comps["lm"] + comps["mlp"])
comps["glmbag"] = lgr(ob.te_xgb_glm_bag.values)
W = [0, .02, .04, .06, .08, .1, .15]
for k, v in comps.items():
    A = np.array([fz((1 - w) * base + w * v) for w in W]); nest = np.array([A[np.argmax(np.delete(A, f, 1).mean(1)), f] for f in range(5)])
    print(k, " ".join(f"{w}:{(r.mean()-ref.mean())*1e5:+.2f}({(r>ref).sum()})" for w, r in zip(W, A)), "| nested", f"{(nest.mean()-ref.mean())*1e5:+.2f} ({(nest>ref).sum()}/5)", flush=True)
