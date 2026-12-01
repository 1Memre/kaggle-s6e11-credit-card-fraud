"""Self-built second stack ("B") from sources mostly NOT in v6: goodpjw artifact members with their full-data REFIT test files,
Malyshev pool members (lazyyeou / Nilanjan / Malyshev), plus the two target-first LMs. Same nested folds, quantile-mapped test.
Reports CV and test-vs-OOF disagreement with v6 and goodpjw's stack, then 3-way mixes."""
import sys, json, os, numpy as np, pandas as pd
from scipy.stats import rankdata, spearmanr
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
sys.path.insert(0, "src"); from features import folds
C = float(next((a.split("=")[1] for a in sys.argv if a.startswith("C=")), 0.01))
y = pd.read_csv("data/train.csv", usecols=["is_fraud"]).is_fraud.astype(int).values; F = folds(y)
def z(v):
    v = v.astype(np.float64)
    return np.log(np.clip(v, 1e-7, 1 - 1e-7) / (1 - np.clip(v, 1e-7, 1 - 1e-7))) if v.min() >= 0 and v.max() <= 1 else v
G = "ext/gart/"; O, T = {}, {}
TESTPICK = {"gb_bag5": "gb_testbag_full", "gbn_bag5_w128": "gbn_w128_testbag_full", "gbn_bag5_w512": "gbn_w512_testbag_full"}
for f in sorted(os.listdir(G)):
    if not f.endswith("_oof.npy") or "glmoof" in f or f.startswith("gb_s"): continue
    n = f[:-len("_oof.npy")]
    for cand in [TESTPICK.get(n), n + "_full", n + "_test"]:
        if cand and os.path.exists(G + cand + ".npy"): O["g_" + n] = z(np.load(G + f)); T["g_" + n] = z(np.load(G + cand + ".npy")); break
zb = np.load("ext/maly/pool_bank.npz"); mm = json.load(open("ext/maly/pool_manifest.json"))
for j, nm in enumerate(mm["names"]):
    if not nm.startswith("good_"): O["y_" + nm] = z(zb["oof"][:, j]); T["y_" + nm] = z(zb["test"][:, j])
O["gpt2"] = np.load("ext/gpt2/oof.npy").astype(float); T["gpt2"] = np.load("ext/gpt2/test.npy").astype(float)
O["mlm"] = np.load("ext/mlm/lm_oof.npy").astype(float); T["mlm"] = np.load("ext/mlm/lm_test.npy").astype(float)
O, T = pd.DataFrame(O), pd.DataFrame(T)
for k in T.columns:
    srt = np.sort(O[k].values); q = (rankdata(T[k]) - 0.5) / len(T); T[k] = np.interp(q * (len(srt) - 1), np.arange(len(srt)), srt)
print("stack B members:", O.shape[1])
oof = np.zeros(len(y)); fa = []
for a, b in F:
    mu, sd = O.iloc[a].mean(), O.iloc[a].std()
    m = LogisticRegression(C=C, max_iter=5000, tol=1e-8).fit((O.iloc[a] - mu) / sd, y[a])
    oof[b] = m.decision_function((O.iloc[b] - mu) / sd); fa.append(roc_auc_score(y[b], oof[b]))
mu, sd = O.mean(), O.std(); full = LogisticRegression(C=C, max_iter=5000, tol=1e-8).fit((O - mu) / sd, y)
tst = full.decision_function((T - mu) / sd)
print(f"stack B C={C}: per-fold {np.round(fa,5).tolist()} fold-mean {np.mean(fa):.5f}")
np.save("oof/stackB_oof.npy", oof); np.save("oof/stackB_test.npy", tst)
v6o = np.load("oof/stack_wide_plus_v3_mlm_qmap_C0.01_oof.npy"); v6t = pd.read_csv("subs/stack_wide_plus_v3_mlm_qmap_C0.01.csv").is_fraud.values
g12o = np.load("ext/gstack/wide_lm_stack_nested.npy").astype(float); g12t = np.load("ext/gstack/wide_lm_stack_test.npy").astype(float)
d = lambda a, b: 1 - spearmanr(a, b).correlation
print(f"B vs v6:  OOF {d(oof, v6o):.5f} test {d(tst, v6t):.5f} | B vs g12: OOF {d(oof, g12o):.5f} test {d(tst, g12t):.5f}")
lg = lambda r: np.log(r / (1 - r)); rk = lambda v: lg((rankdata(v) - 0.5) / len(v))
S = {"v6": (v6o, v6t), "g12": (g12o, g12t), "B": (oof, tst)}
ids = pd.read_csv("data/test.csv", usecols=["id"]).id
for name, ws in [("v7 = v6+g12", {"v6": .5, "g12": .5}), ("v6+g12+B (1/3 each)", {"v6": 1/3, "g12": 1/3, "B": 1/3}), ("v6+B", {"v6": .5, "B": .5})]:
    fm = np.mean([roc_auc_score(y[b], sum(w * rk(S[k][0][b]) for k, w in ws.items())) for _, b in F])
    print(f"{name:24s} fold-mean {fm:.5f}")
    if "B" in ws:
        mt = sum(w * rk(S[k][1]) for k, w in ws.items())
        pd.DataFrame({"id": ids, "is_fraud": 1 / (1 + np.exp(-mt))}).to_csv("subs/v8_" + "_".join(ws) + ".csv", index=False)
