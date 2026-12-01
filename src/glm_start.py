"""New own member, busyaprime-style 'GLM-start booster' (their best single, OOF 0.951) but on OUR te3 key set:
1) logistic GLM on the in-fold TE log-odds of all te3 keys (+ raw numerics standardized);
2) LightGBM (4 leaves) boosted FROM the GLM margin (init_score), raw + TE features.
Honest: for scored fold f, train rows get inner-OOF TE and inner-OOF GLM margins; val/test get TE/GLM fit on the whole train part.
Saves oof/glmstart_oof.npy + oof/glmstart_test.npy; then tests the member on the clean / full v28-type stack."""
import sys, time, numpy as np, pandas as pd, lightgbm as lgb
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
exec(open("src/pl_te.py").read().split("res = {")[0])          # K (te3 keys), names, RAW, te_block, folds, y, n, nt
lo = lambda p: np.log(p / (1 - p))
def glm_fit(X, yy): mu, sd = X.mean(0), X.std(0) + 1e-9; return LogisticRegression(C=0.05, max_iter=3000).fit((X - mu) / sd, yy), mu, sd
def glm_pred(m, X): g, mu, sd = m; return g.decision_function((X - mu) / sd)
oof = np.zeros(n); tst = np.zeros(nt); te_idx = np.arange(n, n + nt)
for f, (a, b) in enumerate(folds(y)):
    t0 = time.time(); ya = y[a]; prior = ya.mean(); inner = list(StratifiedKFold(5, shuffle=True, random_state=SEED + 10 + f).split(np.zeros(len(a)), ya))
    XA = np.zeros((len(a), len(names)), np.float32)
    for keep, out in inner: XA[out] = te_block(a[keep], ya[keep], a[out], prior)
    XB = te_block(a, ya, b, prior); XT = te_block(a, ya, te_idx, prior)
    GA, GB, GT = [lo(np.clip(M, 1e-6, 1 - 1e-6)) for M in (XA, XB, XT)]
    FA, FB, FT = [np.hstack([G, RAW[idx]]) for G, idx in ((GA, a), (GB, b), (GT, te_idx))]
    init_a = np.zeros(len(a))                                  # inner-OOF GLM margin for the train rows
    for keep, out in inner: init_a[out] = glm_pred(glm_fit(FA[keep], ya[keep]), FA[out])
    gm = glm_fit(FA, ya); init_b, init_t = glm_pred(gm, FB), glm_pred(gm, FT)
    i_tr, i_es = train_test_split(np.arange(len(a)), test_size=0.1, stratify=ya, random_state=f)
    LA, LB, LT = np.hstack([RAW[a], XA]), np.hstack([RAW[b], XB]), np.hstack([RAW[te_idx], XT])
    m = lgb.LGBMClassifier(objective="binary", learning_rate=0.03, num_leaves=4, min_child_samples=200, subsample=0.8, subsample_freq=1, colsample_bytree=0.5,
                           reg_lambda=5.0, n_estimators=20000, verbose=-1, n_jobs=4, random_state=0)
    m.fit(LA[i_tr], ya[i_tr], init_score=init_a[i_tr], eval_set=[(LA[i_es], ya[i_es])], eval_init_score=[init_a[i_es]], eval_metric="auc", callbacks=[lgb.early_stopping(300, verbose=False)])
    oof[b] = init_b + m.predict(LB, raw_score=True); tst += (init_t + m.predict(LT, raw_score=True)) / 5
    print(f"fold {f}: GLM {roc_auc_score(y[b], init_b):.5f} -> GLM-start LGBM {roc_auc_score(y[b], oof[b]):.5f} iters {m.best_iteration_} ({time.time()-t0:.0f}s)", flush=True)
np.save("oof/glmstart_oof.npy", oof); np.save("oof/glmstart_test.npy", tst)
fm = lambda s: np.array([roc_auc_score(y[bb], s[bb]) for _, bb in folds(y)]); print(f"GLM-start member OOF {fm(oof).mean():.5f}", flush=True)
O = pd.read_parquet("cache/stack_O.parquet").astype(np.float64); leaky = pd.read_csv("cache/leaky_members.csv").iloc[:, 0].tolist(); Z = np.load("cache/busya_Z_oof.npy")
def cv(X, C=0.03):
    o = np.zeros(n)
    for aa, bb in folds(y):
        mu, sd = X[aa].mean(0), X[aa].std(0) + 1e-9; o[bb] = LogisticRegression(C=C, max_iter=5000, tol=1e-8).fit((X[aa] - mu) / sd, y[aa]).decision_function((X[bb] - mu) / sd)
    return fm(o)
print("max corr with stack members", round(O.corrwith(pd.Series(oof)).max(), 4), "| with busya", round(max(np.corrcoef(oof, Z[:, j])[0, 1] for j in range(Z.shape[1])), 4), flush=True)
for nm, cols in [("clean", [k for k in O.columns if k not in leaky]), ("full", list(O.columns))]:
    base = np.column_stack([O[cols].values, Z]); B = cv(base); r = cv(np.column_stack([base, oof]))
    print(f"[{nm}] v28-type {B.mean():.5f} -> + GLM-start member {r.mean():.5f} ({(r.mean()-B.mean())*1e5:+.1f}e-5, {sum(r > B)}/5)", flush=True)
