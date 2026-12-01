"""Does a full-data refit beat the 5-fold-model average on unseen rows? Holdout H = fold 0 (140k). On the other 560k rows:
(a) 5-fold CV models (each on 448k) averaged on H  vs  (b) one model refit on all 560k, scored on H. Same LGBM + TE harness."""
import sys, numpy as np
exec(open("src/pl_te.py").read().split("res = {")[0])
for hf in (0, 1):
    D, H = folds(y)[hf]; yd = y[D]
    def model(a):   # train on rows a (subset of D), predict H
        ya = y[a]; prior = ya.mean(); inner = list(StratifiedKFold(5, shuffle=True, random_state=SEED + 10).split(np.zeros(len(a)), ya))
        XA = np.zeros((len(a), len(names)), np.float32)
        for keep, o in inner: XA[o] = te_block(a[keep], ya[keep], a[o], prior)
        return fit_pred(np.hstack([RAW[a], XA]), ya, [np.hstack([RAW[H], te_block(a, ya, H, prior)])], hf)[0]
    avg = np.zeros(len(H))
    for k, (ia, _) in enumerate(StratifiedKFold(5, shuffle=True, random_state=7).split(np.zeros(len(D)), yd)):
        p = model(D[ia]); avg += p / 5; print(f"  holdout {hf} fold-model {k}: {roc_auc_score(y[H], p):.5f}", flush=True)
    full = model(D)
    print(f"holdout {hf}: 5-fold average {roc_auc_score(y[H], avg):.5f}   full refit {roc_auc_score(y[H], full):.5f}   "
          f"refit gain {(roc_auc_score(y[H], full)-roc_auc_score(y[H], avg))*1e5:+.0f}e-5   blend {roc_auc_score(y[H], avg+full):.5f}", flush=True)
