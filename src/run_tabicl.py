"""TabICL (tabular foundation model, in-context learning) as a new stack member, on raw columns.
Same 5 folds. For fold k the context is drawn ONLY from the fold's training part: all its frauds + negatives up to NCTX rows.
OOF = predictions for the held-out fold; test = mean over the 5 fold models. Per-fold results are cached (resumable).
Usage: python src/run_tabicl.py [NCTX=50000] [NEST=4] [CH=5000] [SEED=0]"""
import sys, os, time, numpy as np, pandas as pd, torch
sys.path.insert(0, "src"); from features import load, folds, CAT_STR
from tabicl import TabICLClassifier
from sklearn.metrics import roc_auc_score
opt = dict(a.split("=") for a in sys.argv[1:] if "=" in a)
NCTX, NEST, CH, SEED = int(opt.get("NCTX", 50000)), int(opt.get("NEST", 4)), int(opt.get("CH", 5000)), int(opt.get("SEED", 0))
tag = f"tabicl_c{NCTX // 1000}k_e{NEST}_s{SEED}"; os.makedirs("cache/tabicl", exist_ok=True)
tr, te, y, _ = load()
X = tr.drop(columns=["id"]); XT = te.drop(columns=["id"])
for c in CAT_STR:
    cats = sorted(set(X[c]) | set(XT[c])); X[c] = pd.Categorical(X[c], cats); XT[c] = pd.Categorical(XT[c], cats)
dev = "mps" if torch.backends.mps.is_available() else "cpu"
oof = np.full(len(y), np.nan); tst = np.zeros(len(XT)); t0 = time.time()
pred = lambda m, D: np.concatenate([m.predict_proba(D.iloc[i:i + CH])[:, 1] for i in range(0, len(D), CH)])
for f, (a, b) in enumerate(folds(y)):
    cf = f"cache/tabicl/{tag}_f{f}.npz"
    if os.path.exists(cf):
        z = np.load(cf); oof[b] = z["oof"]; tst += z["tst"] / 5; print(f"fold {f}: cached", flush=True); continue
    rs = np.random.RandomState(SEED * 100 + f)
    pos = a[y[a] == 1]; neg = a[y[a] == 0]
    ctx = np.r_[pos, rs.choice(neg, NCTX - len(pos), replace=False)]
    m = TabICLClassifier(device=dev, n_estimators=NEST, batch_size=1, use_amp=True, kv_cache=True, random_state=SEED)
    m.fit(X.iloc[ctx], y[ctx])
    ob = pred(m, X.iloc[b]); print(f"fold {f}: OOF AUC {roc_auc_score(y[b], ob):.5f} ({time.time() - t0:.0f}s)", flush=True)
    tb = pred(m, XT); np.savez(cf, oof=ob, tst=tb); oof[b] = ob; tst += tb / 5
    print(f"fold {f}: test done ({time.time() - t0:.0f}s)", flush=True)
    del m; torch.mps.empty_cache() if dev == "mps" else None
fa = [roc_auc_score(y[b], oof[b]) for _, b in folds(y)]
print(f"{tag}: per-fold {np.round(fa, 5).tolist()} fold-mean {np.mean(fa):.5f}")
np.save(f"oof/{tag}_oof.npy", oof); np.save(f"oof/{tag}_test.npy", tst)
