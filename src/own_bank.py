"""Our own small bank, busyaprime-style: busya's 53 near-duplicate members added +6e-5 together although each alone was ~0.
Train 12 variants of the honest GLM-start booster on our te3 keys (TE smoothing, leaves, column sampling, GLM C, seed),
save each OOF/test, then test the whole bank on the clean and full v28-type stacks."""
import sys, time, numpy as np, pandas as pd, lightgbm as lgb
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
exec(open("src/pl_te.py").read().split("res = {")[0])
lo = lambda p: np.log(p / (1 - p)); te_idx = np.arange(n, n + nt)
def glm_fit(X, yy, C): mu, sd = X.mean(0), X.std(0) + 1e-9; return LogisticRegression(C=C, max_iter=3000).fit((X - mu) / sd, yy), mu, sd
def glm_pred(m, X): g, mu, sd = m; return g.decision_function((X - mu) / sd)
VAR = [dict(sm=s, lv=l, cs=c, C=gc, seed=sd) for s, l, c, gc, sd in [
    (20, 4, 0.5, 0.05, 1), (300, 4, 0.5, 0.05, 2), (100, 3, 0.5, 0.05, 3), (100, 6, 0.5, 0.05, 4), (100, 4, 0.3, 0.05, 5), (100, 4, 0.8, 0.05, 6),
    (100, 4, 0.5, 0.01, 7), (100, 4, 0.5, 0.3, 8), (50, 3, 0.4, 0.02, 9), (200, 5, 0.6, 0.1, 10), (30, 4, 0.5, 0.05, 11), (500, 4, 0.5, 0.05, 12)]]
F_ = folds(y); fm = lambda s: np.array([roc_auc_score(y[bb], s[bb]) for _, bb in F_])
OO, TT = [], []
for vi, v in enumerate(VAR):
    SM = v["sm"]; oof = np.zeros(n); tst = np.zeros(nt); t0 = time.time()
    for f, (a, b) in enumerate(F_):
        ya = y[a]; prior = ya.mean(); inner = list(StratifiedKFold(5, shuffle=True, random_state=SEED + 10 + f).split(np.zeros(len(a)), ya))
        XA = np.zeros((len(a), len(names)), np.float32)
        for keep, out in inner: XA[out] = te_block(a[keep], ya[keep], a[out], prior)
        XB = te_block(a, ya, b, prior); XT = te_block(a, ya, te_idx, prior)
        FA, FB, FT = [np.hstack([lo(np.clip(M, 1e-6, 1 - 1e-6)), RAW[idx]]) for M, idx in ((XA, a), (XB, b), (XT, te_idx))]
        init_a = np.zeros(len(a))
        for keep, out in inner: init_a[out] = glm_pred(glm_fit(FA[keep], ya[keep], v["C"]), FA[out])
        gm = glm_fit(FA, ya, v["C"]); init_b, init_t = glm_pred(gm, FB), glm_pred(gm, FT)
        i_tr, i_es = train_test_split(np.arange(len(a)), test_size=0.1, stratify=ya, random_state=f + 100 * v["seed"])
        LA, LB, LT = np.hstack([RAW[a], XA]), np.hstack([RAW[b], XB]), np.hstack([RAW[te_idx], XT])
        m = lgb.LGBMClassifier(objective="binary", learning_rate=0.03, num_leaves=v["lv"], min_child_samples=200, subsample=0.8, subsample_freq=1, colsample_bytree=v["cs"],
                               reg_lambda=5.0, n_estimators=20000, verbose=-1, n_jobs=4, random_state=v["seed"])
        m.fit(LA[i_tr], ya[i_tr], init_score=init_a[i_tr], eval_set=[(LA[i_es], ya[i_es])], eval_init_score=[init_a[i_es]], eval_metric="auc", callbacks=[lgb.early_stopping(300, verbose=False)])
        oof[b] = init_b + m.predict(LB, raw_score=True); tst += (init_t + m.predict(LT, raw_score=True)) / 5
    np.save(f"oof/ownbank_{vi}_oof.npy", oof); np.save(f"oof/ownbank_{vi}_test.npy", tst); OO.append(oof); TT.append(tst)
    print(f"variant {vi} {v}: OOF {fm(oof).mean():.5f} ({time.time()-t0:.0f}s)", flush=True)
O = pd.read_parquet("cache/stack_O.parquet").astype(np.float64); leaky = pd.read_csv("cache/leaky_members.csv").iloc[:, 0].tolist(); Z = np.load("cache/busya_Z_oof.npy")
g0 = np.load("oof/glmstart_oof.npy"); W = np.column_stack(OO + [g0])
def cv(X, C=0.03):
    o = np.zeros(n)
    for aa, bb in F_:
        mu, sd = X[aa].mean(0), X[aa].std(0) + 1e-9; o[bb] = LogisticRegression(C=C, max_iter=5000, tol=1e-8).fit((X[aa] - mu) / sd, y[aa]).decision_function((X[bb] - mu) / sd)
    return fm(o)
for nm, cols in [("clean", [k for k in O.columns if k not in leaky]), ("full", list(O.columns))]:
    base = np.column_stack([O[cols].values, Z]); B = cv(base); r = cv(np.column_stack([base, W]))
    print(f"[{nm}] v28-type {B.mean():.5f} -> + own bank (13) {r.mean():.5f} ({(r.mean()-B.mean())*1e5:+.1f}e-5, {sum(r > B)}/5) per-fold {np.round((r-B)*1e5,1).tolist()}", flush=True)
