"""ALTUNOK S6E9 idea #3: generator-aware ridge LR on cross-fitted log-odds of GPT-2 token x context cells.
Each float value is written by GPT-2 as BPE tokens (' 1269.35' -> ' 12' '69' '.' '35'); the token chosen may depend on what was
already written in the row (context). Cells = (token key of a float column) x (one context column). Log-odds per cell are
target-encoded in-fold (inner 5-fold for training rows). Model = L2 logistic regression. Then: does it add to the CLEAN stack?"""
import sys, time, numpy as np, pandas as pd
from tokenizers import Tokenizer
from sklearn.model_selection import StratifiedKFold
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
sys.path.insert(0, "src"); from features import *; from te2 import FLOATS
tr, te, y, _ = load(); n, nt = len(tr), len(te)
cols = [c for c in tr.columns if c != "id"]; full = pd.concat([tr[cols], te[cols]], ignore_index=True)
raw = pd.concat([pd.read_csv("data/train.csv", dtype=str, usecols=list(FLOATS)), pd.read_csv("data/test.csv", dtype=str, usecols=list(FLOATS))], ignore_index=True)
tok = Tokenizer.from_file("ext/qcnn/gpt2-tokenizer.json")
TK = {}
for c in FLOATS:
    m1, m12, md = {}, {}, {}
    for s in raw[c].unique():
        t = tok.encode(" " + s).tokens; i = t.index(".") if "." in t else len(t); ip, dp = t[:i], t[i + 1:]
        m1[s] = f"{len(ip)}|{ip[0]}"; m12[s] = "|".join(t[:2]); md[s] = "|".join(dp) if dp else "-"
    for nm, mp in [("tk1", m1), ("tk12", m12), ("dec", md)]: TK[f"{nm}_{c}"] = pd.factorize(raw[c].map(mp))[0].astype(np.int64)
CTX = {c: pd.factorize(full[c].astype(str))[0] for c in CAT_STR + BOOLS + ["cvv_retry_count", "prior_disputes", "time_of_day_hour"]}
CTX["txn24"] = np.minimum(full["txn_count_last_24h"].values, 8)
CELLS = {}
for tk, kv in TK.items():
    CELLS[tk] = kv
    for cn, cv in CTX.items(): CELLS[f"{tk}x{cn}"] = kv * 1000 + cv
CELLS = {k: pd.factorize(v)[0] for k, v in CELLS.items()}; names = list(CELLS); print(len(names), "cells", flush=True)
M = 20.0
def lo(fit, yfit, rows, prior):
    X = np.zeros((len(rows), len(names)), np.float32); lp = np.log(prior / (1 - prior))
    for j, nm in enumerate(names):
        k = CELLS[nm]; L = k.max() + 1; s = np.bincount(k[fit], weights=yfit, minlength=L); c = np.bincount(k[fit], minlength=L)
        p = (s + prior * M) / (c + M); X[:, j] = np.log(p[k[rows]] / (1 - p[k[rows]])) - lp
    return X
oof = np.zeros(n); tpred = np.zeros(nt); aucs = []
for f, (a, b) in enumerate(folds(y)):
    t0 = time.time(); prior = y[a].mean(); XA = np.zeros((len(a), len(names)), np.float32)
    for keep, out in StratifiedKFold(5, shuffle=True, random_state=SEED + 10 + f).split(np.zeros(len(a)), y[a]): XA[out] = lo(a[keep], y[a][keep], a[out], prior)
    XB = lo(a, y[a], b, prior); mu, sd = XA.mean(0), XA.std(0) + 1e-6
    m = LogisticRegression(C=0.05, max_iter=3000).fit((XA - mu) / sd, y[a]); oof[b] = m.decision_function((XB - mu) / sd)
    aucs.append(roc_auc_score(y[b], oof[b])); print(f"fold {f} AUC {aucs[-1]:.5f} ({time.time()-t0:.0f}s)", flush=True); del XA
np.save("oof/tokctx_lr_oof.npy", oof); print("tokctx LR OOF", round(np.mean(aucs), 5), flush=True)
# contribution to the clean stack (honest 2nd stage)
s_cl = np.load("cache/s_clean_oof.npy"); F = folds(y); fm = lambda s: np.array([roc_auc_score(y[b], s[b]) for _, b in F])
def st2(Z):
    o = np.zeros(n)
    for a, b in F:
        mu, sd = Z[a].mean(0), Z[a].std(0) + 1e-9; o[b] = LogisticRegression(C=1.0, max_iter=2000).fit((Z[a] - mu) / sd, y[a]).decision_function((Z[b] - mu) / sd)
    return fm(o)
r0, r1 = st2(s_cl[:, None]), st2(np.column_stack([s_cl, oof]))
print(f"corr with clean stack {np.corrcoef(s_cl, oof)[0,1]:.4f}; clean {r0.mean():.5f} -> +tokctx {r1.mean():.5f} ({(r1.mean()-r0.mean())*1e5:+.1f}e-5, {sum(r1>r0)}/5)")
