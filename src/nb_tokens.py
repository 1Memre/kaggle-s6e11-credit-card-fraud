"""29 Nov: new member — token Naive Bayes. Each column -> tokens (exact value; for numbers: int part, decimal part, length,
char at each position from left/right). In-fold smoothed log-odds per token, NB score = sum. Out-of-fold on our folds, test from full train.
Also a 'weighted NB' = in-fold L2 LR on the per-token-type log-odds (nested inside folds via inner OOF)."""
import sys, numpy as np, pandas as pd
sys.path.insert(0, "src"); from features import folds
from sklearn.metrics import roc_auc_score
tr = pd.read_csv("data/train.csv", dtype=str); te = pd.read_csv("data/test.csv", dtype=str)
y = tr.is_fraud.astype(float).astype(int).values; n = len(y); F = folds(y)
al = pd.concat([tr.drop(columns=["is_fraud"]), te], ignore_index=True); cols = [c for c in al.columns if c != "id"]
TOK = {}
for c in cols:
    s = al[c].fillna("NA"); TOK[c] = s.values
    if s.str.contains(r"^-?\d+(\.\d+)?$").mean() > 0.9 and s.nunique() > 30:
        ip = s.str.split(".").str[0]; dp = s.str.split(".").str[1].fillna("")
        TOK[c + ":int"] = ip.values; TOK[c + ":dec"] = dp.values; TOK[c + ":len"] = s.str.len().astype(str).values
        for i in range(4): TOK[f"{c}:L{i}"] = s.str[i:i + 1].values + "|" + s.str.len().astype(str).values
        for i in range(1, 4): TOK[f"{c}:R{i}"] = s.str[-i].fillna("").values
print("token types", len(TOK), flush=True)
codes = {k: pd.factorize(v)[0] for k, v in TOK.items()}
def lo_table(code, idx, a=30.0):
    m = code.max() + 1; pos = np.bincount(code[idx], weights=y[idx], minlength=m); cnt = np.bincount(code[idx], minlength=m); p = y[idx].mean()
    return np.log((pos + a * p) / (cnt - pos + a * (1 - p))) - np.log(p / (1 - p))
def feats(idx_fit, rows):
    return np.column_stack([lo_table(codes[k], idx_fit)[codes[k][rows]] for k in TOK])
oof_nb = np.zeros(n); oof_w = np.zeros(n)
from sklearn.linear_model import LogisticRegression
for f, (a, b) in enumerate(F):
    Xb = feats(a, b); oof_nb[b] = Xb.sum(1)
    # weighted: inner 4-fold OOF of token log-odds on 'a' to fit LR weights honestly
    Xa = np.zeros((len(a), len(TOK))); ia = np.arange(len(a)); rng = np.random.RandomState(f); part = rng.randint(0, 4, len(a))
    for q in range(4): Xa[part == q] = feats(a[part != q], a[part == q])
    lr = LogisticRegression(C=0.1, max_iter=3000).fit(Xa, y[a]); oof_w[b] = lr.decision_function(Xb)
    print(f"fold {f}: NB {roc_auc_score(y[b], oof_nb[b]):.5f} weighted {roc_auc_score(y[b], oof_w[b]):.5f}", flush=True)
print("OOF NB", round(roc_auc_score(y, oof_nb), 5), "weighted", round(roc_auc_score(y, oof_w), 5), flush=True)
allidx = np.arange(n); test_rows = np.arange(n, len(al))
Xt = feats(allidx, test_rows); t_nb = Xt.sum(1)
Xa = np.zeros((n, len(TOK))); part = np.zeros(n, int)
for f, (a, b) in enumerate(F): part[b] = f
for q in range(5): Xa[part == q] = feats(np.where(part != q)[0], np.where(part == q)[0])
t_w = LogisticRegression(C=0.1, max_iter=3000).fit(Xa, y).decision_function(Xt)
np.save("oof/nbtok_oof.npy", oof_nb); np.save("oof/nbtok_test.npy", t_nb); np.save("oof/nbtokw_oof.npy", oof_w); np.save("oof/nbtokw_test.npy", t_w)
