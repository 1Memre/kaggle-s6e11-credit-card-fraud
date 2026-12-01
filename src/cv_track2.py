"""CV track, round 2 (honest):
C1) learned meta-blender: L2 LR over the 5 final components [S32, sam2, g12, gcv, kirderf] (fold-honest) instead of fixed weights.
C2) busya-only stack (LR on its 53 members) added as ONE extra member of the wide stack (stack feature), clean + full.
C3) kirderf's independent stack added as ONE extra member of the wide stack, clean + full."""
import sys, numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
src = open("src/nbr_smooth.py").read().split("S0 = St(")[0]; exec(src)
def cv(X, C=0.03):
    o = np.zeros(n)
    for a, b in F:
        mu, sd = X[a].mean(0), X[a].std(0) + 1e-9; o[b] = LogisticRegression(C=C, max_iter=5000, tol=1e-8).fit((X[a] - mu) / sd, y[a]).decision_function((X[b] - mu) / sd)
    return o
kir = L(np.load("ext/kirderf/stack_nested_oof.npy").astype(np.float64)); S32 = L(np.load("oof/stack_v32_oof.npy"))
comps = [S32, L(pd.read_csv("ext/sameer2/oof.csv").nested_winner.values), L(np.load("ext/gstack/wide_lm_stack_nested.npy")), L(np.load("oof/gcv_replay_oof.npy")), kir]
Bm = fm(sum(w * c for w, c in zip((.125, .125, .25, .5), comps[:4]))); print(f"v32 fixed mix {Bm.mean():.5f}", flush=True)
for C in (0.01, 1.0):
    r = fm(cv(np.column_stack(comps), C)); print(f"C1 LR meta-blender C={C}: {(r.mean()-Bm.mean())*1e5:+.1f}e-5 ({sum(r > Bm)}/5)", flush=True)
Z = np.load("cache/busya_Z_oof.npy"); bst = cv(Z)
O = pd.read_parquet("cache/stack_O.parquet").astype(np.float64); leaky = pd.read_csv("cache/leaky_members.csv").iloc[:, 0].tolist()
for nm, cols in [("clean", [k for k in O.columns if k not in leaky]), ("full", list(O.columns))]:
    base = np.column_stack([O[cols].values, Z]); B = fm(cv(base))
    r2 = fm(cv(np.column_stack([base, bst]))); r3 = fm(cv(np.column_stack([base, kir])))
    print(f"[{nm}] v28-type {B.mean():.5f} | C2 +busya-stack feature {(r2.mean()-B.mean())*1e5:+.1f}e-5 ({sum(r2 > B)}/5) | C3 +kirderf feature {(r3.mean()-B.mean())*1e5:+.1f}e-5 ({sum(r3 > B)}/5)", flush=True)
