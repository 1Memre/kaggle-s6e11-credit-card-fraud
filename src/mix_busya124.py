"""29 Nov: busyaprime '124 voices' nested stack OOF as an extra component on top of v68a recipe (mix + Wall 0.3 + expanded zones)."""
import numpy as np, pandas as pd
exec(open("src/cv_ideas29.py").read().split("K = list(C)")[0])
C["b124"] = lgr(np.load("ext/busya124/stack_nested_oof.npy").astype(float))
from sklearn.metrics import roc_auc_score
print("b124 OOF", round(roc_auc_score(y, C["b124"]), 6), "corr with st / wall / g12", [round(np.corrcoef(C["b124"], C[k])[0, 1], 4) for k in ["st", "wall", "g12"]])
mixv = .125 * C["st"] + .125 * C["sam2"] + .25 * C["g12"] + .5 * C["gcv"]; base = .7 * lgr(mixv) + .3 * C["wall"]; ref = fz(base)
W = [0, .05, .1, .15, .2, .3]; A = np.array([fz((1 - w) * lgr(base) + w * C["b124"]) for w in W])
for w, r_ in zip(W, A): print(f"w={w:.2f} {r_.mean():.6f} {(r_.mean()-ref.mean())*1e5:+.2f}e-5 ({(r_>ref).sum()}/5) {np.round((r_-ref)*1e5,1)}")
nest = np.array([A[np.argmax(np.delete(A, f, 1).mean(1)), f] for f in range(5)]); print("nested", np.round((nest.mean() - ref.mean()) * 1e5, 2), f"({(nest>ref).sum()}/5)")
