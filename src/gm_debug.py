import sys, numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
sys.path.insert(0, "src"); from features import folds
y = pd.read_csv("data/train.csv", usecols=["is_fraud"]).is_fraud.astype(int).values; F = folds(y); n = len(y)
O = pd.read_parquet("cache/stack_O.parquet").astype(np.float64)
h = pd.read_csv("data/train.csv", dtype=str, usecols=["hours_since_last_txn"]).hours_since_last_txn.values
fold = np.zeros(n, int)
for k, (_, b) in enumerate(F): fold[b] = k
def gm(v, grp):
    g = pd.factorize(pd.Series(h) + "#" + pd.Series(grp).astype(str))[0]; cnt = np.bincount(g); sm = np.bincount(g, weights=v)
    return np.where(cnt[g] > 1, (sm[g] - v) / np.maximum(cnt[g] - 1, 1), v), cnt[g]
def cv(X):
    out = []
    for a, b in F:
        mu, sd = X[a].mean(0), X[a].std(0) + 1e-9; m = LogisticRegression(C=0.03, max_iter=3000).fit((X[a] - mu) / sd, y[a]); out.append(roc_auc_score(y[b], m.decision_function((X[b] - mu) / sd)))
    return np.mean(out)
c = "q_sameer_glm10f"; v = O[c].values; g1, cn = gm(v, fold)
print("member alone", round(cv(v[:, None]), 5), "| member+gm", round(cv(np.column_stack([v, g1])), 5))
# diagnostics: is the effect from singletons (gm == own value) ?
single = cn == 1; print("share of rows alone in their same-fold group:", single.mean().round(4), "| fraud rate singletons", y[single].mean().round(4), "others", y[~single].mean().round(4))
print("member + singleton flag", round(cv(np.column_stack([v, single.astype(float)])), 5), "| + log group size", round(cv(np.column_stack([v, np.log(cn)])), 5))
b_int = pd.read_csv("data/train.csv", dtype=str, usecols=["account_balance_usd"]).account_balance_usd.str.split(".").str[0].values
def gmk(v, kv):
    g = pd.factorize(pd.Series(kv) + "#" + pd.Series(fold).astype(str))[0]; cnt = np.bincount(g); sm = np.bincount(g, weights=v)
    return np.where(cnt[g] > 1, (sm[g] - v) / np.maximum(cnt[g] - 1, 1), v), cnt[g]
gb, cb = gmk(v, b_int); print("member + gm_balance_int", round(cv(np.column_stack([v, gb])), 5), "| singleton share", (cb == 1).mean().round(4))
top = ["q_sameer_glm10f", "q_gb_bag5", "b_gb_bag10", "q_megayak_shallow_tree", "b_gbx_bag5", "m_glm_boost"]
X = np.column_stack([O[t].values for t in top]); print("6 members", round(cv(X), 5))
Xh = np.column_stack([X] + [gm(O[t].values, fold)[0] for t in top]); print("6 + gm_h", round(cv(Xh), 5))
Xb = np.column_stack([X] + [gmk(O[t].values, b_int)[0] for t in top]); print("6 + gm_b", round(cv(Xb), 5))
print("--- pair test: [ref, gm_ref, c, gm_c] vs [ref, c]; ref = gpt2 ---")
ref = O["gpt2"].values; gref = gm(ref, fold)[0]
cands = list(dict.fromkeys(top + ["mlm", "q_masaya_gpt2", "s_v6_glm10", "q_sadam_v6_gb_lgb", "o3_lgb", "o_lgbA", "g26", "n_sb_stack", "a_59abebeed6b8fa2d", "y_lazy_lgb_l4_bag", "c_glm_v2", "qcnn", "gp2"]))
for c in cands:
    if c not in O: continue
    w = O[c].values; base2 = cv(np.column_stack([ref, w])); full = cv(np.column_stack([ref, gref, w, gm(w, fold)[0]]))
    print(f"{c:28s} base {base2:.5f}  +gm {full:.5f}  jump {full - base2:+.5f}", flush=True)
