"""TabPFN-3.5 (fast) speed + quality check on fold 0: context = NCTX rows of the train part, predict NQ val rows. Raw columns only."""
import sys, time, os, numpy as np, pandas as pd, torch
from sklearn.metrics import roc_auc_score
sys.path.insert(0, "src"); from features import *
from tabpfn import TabPFNClassifier
from tabpfn.constants import ModelVersion
opt = dict(a.split("=") for a in sys.argv[1:] if "=" in a); NCTX = int(opt.get("ctx", 10000)); NQ = int(opt.get("nq", 20000)); VER = opt.get("v", "v3.5-fast")
tr, te, y, _ = load(); a, b = folds(y)[0]; rng = np.random.default_rng(0)
X = tr[NUMS + BOOLS].astype(float).copy()
for c in CAT_STR: X[c] = pd.Categorical(tr[c]).codes
ctx = rng.choice(a, NCTX, replace=False); q = rng.choice(b, NQ, replace=False)
dev = "mps" if torch.backends.mps.is_available() else "cpu"
m = TabPFNClassifier.create_default_for_version(ModelVersion(VER), device=dev, n_estimators=int(opt.get("est", 4)), ignore_pretraining_limits=True,
                                                categorical_features_indices=list(range(len(NUMS) + len(BOOLS), X.shape[1])))
t0 = time.time(); m.fit(X.values[ctx], y[ctx]); t1 = time.time()
p = np.concatenate([m.predict_proba(X.values[q[i:i + 2000]])[:, 1] for i in range(0, NQ, 2000)]); t2 = time.time()
print(f"{VER} {dev} ctx {NCTX} est {opt.get('est', 4)}: fit {t1-t0:.0f}s, predict {NQ} rows {t2-t1:.0f}s ({NQ/(t2-t1):.0f} rows/s), AUC {roc_auc_score(y[q], p):.5f}", flush=True)
