"""29 Nov evening: honest CV ideas on top of v68a recipe (mix + Wall 0.3 + expanded zones).
B) full nested weight grid over 5 components (own stack, sameer2, gstack, gcv, Wall), step 0.1 -> nested (leave-one-fold) selection.
B2) same without gcv (replay, possibly optimistic). A) Wall stack_all as a MEMBER of our v32 stack (refit, C=0.03)."""
import itertools, numpy as np, pandas as pd
from scipy.stats import rankdata
from sklearn.linear_model import LogisticRegression
src = open("src/make_v32.py").read().split("oof = np.zeros(n)")[0]; exec(src)
tr = pd.read_csv("data/train.csv")
B6 = ["is_foreign_transaction", "is_new_merchant", "used_vpn", "ip_country_mismatch", "billing_shipping_mismatch", "is_ai_generated_scam_attempt"]
cl = ((~tr[B6].astype(bool).any(axis=1)) & (tr.cvv_retry_count == 0) & (tr.prior_disputes == 0)).values; v, r = tr.velocity_score.values, tr.merchant_risk_score.values
ze = ((r < 13.1) | (cl & (v <= 4.1) & (r <= 33.8)) | (cl & (v <= 6.0) & (r <= 25.0)) | (r < 13.1) | ((v <= 4.1) & (r <= 21.5)) | ((v <= 5.8) & (r <= 20.1)) | ((v <= 10.0) & (r <= 13.6))
      | (cl & (((v <= 4.1) & (r <= 34.6)) | ((v <= 6.0) & (r <= 25.3)) | ((v <= 10.0) & (r <= 16.8)))))
lgr = lambda q: (lambda rr: np.log(rr / (1 - rr)))((rankdata(q) - 0.5) / len(q))
def fz(x): x = x.copy(); x[ze] = x.min() - 10; return fm(x)
C = {"st": lgr(np.load("oof/stack_v32_oof.npy")), "sam2": lgr(pd.read_csv("ext/sameer2/oof.csv").nested_winner.values),
     "g12": lgr(np.load("ext/gstack/wide_lm_stack_nested.npy")), "gcv": lgr(np.load("oof/gcv_replay_oof.npy")),
     "wall": lgr(pd.read_csv("ext/wall/oof_wall_stack.csv").sort_values("id").stack_all.values)}
K = list(C)
mixv = .125 * C["st"] + .125 * C["sam2"] + .25 * C["g12"] + .5 * C["gcv"]; ref = fz(.7 * lgr(mixv) + .3 * C["wall"])
print("v68 recipe CV", ref.mean().round(6), flush=True)
def grid(keys, step=0.1):
    ws = [w for w in itertools.product(np.round(np.arange(0, 1.0001, step), 3), repeat=len(keys)) if abs(sum(w) - 1) < 1e-9]
    A = np.array([fz(sum(wi * C[k] for wi, k in zip(w, keys))) for w in ws])
    best = int(np.argmax(A.mean(1))); nest = np.array([A[np.argmax(np.delete(A, f, 1).mean(1)), f] for f in range(5)])
    print(f"{'+'.join(keys)}: {len(ws)} combos | in-sample best {ws[best]} {A[best].mean():.6f} ({(A[best].mean()-ref.mean())*1e5:+.2f}e-5) | NESTED {nest.mean():.6f} ({(nest.mean()-ref.mean())*1e5:+.2f}e-5, {(nest>ref).sum()}/5) {np.round((nest-ref)*1e5,1)}", flush=True)
    for f in range(5): print("   fold", f, "picks", ws[int(np.argmax(np.delete(A, f, 1).mean(1)))])
grid(K); grid(["st", "sam2", "g12", "wall"])
# equal weights (mathsonchain style)
eq = fz(sum(C[k] for k in K) / 5); print(f"equal 5: {eq.mean():.6f} ({(eq.mean()-ref.mean())*1e5:+.2f}e-5, {(eq>ref).sum()}/5)", flush=True)
# A) Wall as stack member
O["wall"] = z(pd.read_csv("ext/wall/oof_wall_stack.csv").sort_values("id").stack_all.values)
oof = np.zeros(n)
for a, b in F:
    mu, sd = O.iloc[a].mean(), O.iloc[a].std(); oof[b] = LogisticRegression(C=0.03, max_iter=5000, tol=1e-8).fit((O.iloc[a] - mu) / sd, y[a]).decision_function((O.iloc[b] - mu) / sd)
print("stack + wall member CV", fm(oof).mean().round(6), "vs v32 stack", fm(np.load("oof/stack_v32_oof.npy")).mean().round(6), flush=True)
np.save("oof/stack_v70wall_oof.npy", oof)
C["stw"] = lgr(oof)
m2 = .125 * C["stw"] + .125 * C["sam2"] + .25 * C["g12"] + .5 * C["gcv"]
for ww in [0, .2, .3]:
    r_ = fz((1 - ww) * lgr(m2) + ww * C["wall"]); print(f"  mix with stack+wall, Wall comp {ww}: {r_.mean():.6f} ({(r_.mean()-ref.mean())*1e5:+.2f}e-5, {(r_>ref).sum()}/5)", flush=True)
