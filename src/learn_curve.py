"""Hypothesis: public leaders' test predictions come from models refit on 100% of train (OOF models see 80%). How much AUC does
more training data buy? Learning curve of the plain LGBM + TE harness: train on 25/50/75/100% of the train part, score the val fold."""
import sys, numpy as np
exec(open("src/pl_te.py").read().split("res = {")[0])
rng = np.random.default_rng(0)
for f in (0, 1):
    a_full, b = folds(y)[f]; out = []
    for q in (0.25, 0.5, 0.75, 1.0):
        a = np.sort(rng.choice(a_full, int(q * len(a_full)), replace=False)) if q < 1 else a_full; ya = y[a]; prior = ya.mean()
        inner = list(StratifiedKFold(5, shuffle=True, random_state=SEED + 10 + f).split(np.zeros(len(a)), ya))
        XA = np.zeros((len(a), len(names)), np.float32)
        for keep, o in inner: XA[o] = te_block(a[keep], ya[keep], a[o], prior)
        rb = fit_pred(np.hstack([RAW[a], XA]), ya, [np.hstack([RAW[b], te_block(a, ya, b, prior)])], f)[0]
        out.append(roc_auc_score(y[b], rb)); print(f"fold {f} train {q:.2f} ({len(a)} rows): AUC {out[-1]:.5f}", flush=True)
    print(f"fold {f}: gain 50->100% {(out[3]-out[1])*1e5:+.0f}e-5, 75->100% {(out[3]-out[2])*1e5:+.0f}e-5", flush=True)
