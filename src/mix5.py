"""Public board evidence: busyaprime's TabM (shared folds) gave a large real public step (+0.00027). In v28 the busya members only enter
the wide stack, whose weight in the final mix is 0.125. Test giving busya its own component in the final mix: (a) TabM alone, (b) an
L2 stack of the 53 busya members alone. Nested grid over 5 components (0.125 steps); stack component = clean stack + busya (honest)."""
import sys, itertools, numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
src = open("src/nbr_smooth.py").read().split("S0 = St(")[0]; exec(src)
Z = np.load("cache/busya_Z_oof.npy")
def lrcv(X, C=0.03):
    o = np.zeros(n)
    for a, b in F:
        mu, sd = X[a].mean(0), X[a].std(0) + 1e-9; o[b] = LogisticRegression(C=C, max_iter=5000, tol=1e-8).fit((X[a] - mu) / sd, y[a]).decision_function((X[b] - mu) / sd)
    return o
v28s = np.load("oof/stack_v28_oof.npy")
comps = {"S28": L(v28s), "sam2": L(pd.read_csv("ext/sameer2/oof.csv").nested_winner.values), "g12": L(np.load("ext/gstack/wide_lm_stack_nested.npy")), "gcv": L(np.load("oof/gcv_replay_oof.npy"))}
tabm = Z[:, -1]; man = pd.read_csv("ext/busya/manifest.csv"); jt = list(man.name).index("tabm_dl")
bstack = lrcv(Z); print("busya-only stack CV", fm(bstack).mean().round(5), "| tabm_extra", fm(tabm).mean().round(5), "| tabm_dl", fm(Z[:, jt]).mean().round(5), flush=True)
base = sum(w * comps[k] for w, k in zip((.125, .125, .25, .5), comps)); B = fm(base); print("v28 mix", B.mean().round(5), flush=True)
for extra_nm, extra in [("tabm", L(tabm)), ("busya-stack", L(bstack))]:
    C = list(comps.values()) + [extra]
    grid = [w for w in itertools.product(*[np.arange(0, 1.01, 0.125)] * 5) if abs(sum(w) - 1) < 1e-9]
    A = np.array([fm(sum(wi * c for wi, c in zip(w, C))) for w in grid])
    nest = np.array([A[np.argmax(np.delete(A, f, 1).mean(1)), f] for f in range(5)])
    picks = [grid[np.argmax(np.delete(A, f, 1).mean(1))] for f in range(5)]
    print(f"+{extra_nm}: nested {nest.mean():.5f} ({(nest.mean()-B.mean())*1e5:+.1f}e-5 vs v28 mix, {sum(nest > B)}/5); in-sample best {grid[np.argmax(A.mean(1))]} {A.mean(1).max():.5f}; picks {[tuple(round(float(x),3) for x in p) for p in picks]}", flush=True)
