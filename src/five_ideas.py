"""Five out-of-the-box combination ideas, all honest 5-fold CV on the shared folds (no public board):
1 power-mean mixing of the 4 stack components (ranks in (0,1), generalized mean with exponent p, nested p choice)
2 hierarchical stack: per-family LR stacks (LM / trees / NN / other) on training folds (inner OOF), then LR over family scores
3 interaction LR stack: members + pairwise products of the top-8 members
4 elastic-net stack (saga, l1_ratio 0.1/0.3) vs L2
5 median of standardized member logits as an extra component in the final mix (nested weight)"""
import sys, re, numpy as np, pandas as pd
from scipy.stats import rankdata
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
sys.path.insert(0, "src"); from features import folds
y = pd.read_csv("data/train.csv", usecols=["is_fraud"]).is_fraud.astype(int).values; F = folds(y); n = len(y)
fm = lambda s: np.array([roc_auc_score(y[b], s[b]) for _, b in F]); R = lambda v: (rankdata(v) - 0.5) / len(v); lg = lambda r: np.log(r / (1 - r))
Odf = pd.read_parquet("cache/stack_O.parquet").astype(np.float64); O = Odf.values
S0 = np.load("oof/stack_wide_plus_v3_mlm_qmap_q17_gp_gp2_qc_yk_nb_g26_C0.03_oof.npy"); sam2 = pd.read_csv("ext/sameer2/oof.csv").nested_winner.values
g12 = np.load("ext/gstack/wide_lm_stack_nested.npy"); gcv = np.load("oof/gcv_replay_oof.npy")
W = np.array([.125, .125, .25, .5]); C4 = [S0, sam2, g12, gcv]; v18 = sum(w * lg(R(c)) for w, c in zip(W, C4)); b18 = fm(v18); print(f"v18a (logit-rank mean) {b18.mean():.5f}", flush=True)
def nested(cands, base):   # cands: list of (label, score) ; pick per fold on the other 4 folds
    A = np.array([fm(s) for _, s in cands]); nest = [A[np.argmax(np.delete(A, f, 1).mean(1)), f] for f in range(5)]
    return np.mean(nest), sum(np.array(nest) > base), [cands[np.argmax(np.delete(A, f, 1).mean(1))][0] for f in range(5)]
# 1 power mean of ranks
cands = [(p, (sum(w * R(c) ** p for w, c in zip(W, C4))) ** (1 / p)) for p in (0.25, 0.5, 1, 2, 4, 8)] + [("logit", v18)]
m, b5, picks = nested(cands, b18); print(f"[1] power-mean mixing: nested {m:.5f} better {b5}/5 picks {picks}", flush=True)
# helpers for stacks
def lr(Xa, ya, C=0.03, **kw): return LogisticRegression(C=C, max_iter=5000, tol=1e-8, **kw).fit(Xa, ya)
def std(Xa, Xb): mu, sd = Xa.mean(0), Xa.std(0) + 1e-9; return (Xa - mu) / sd, (Xb - mu) / sd
base_f = []
for a, b in F:
    Xa, Xb = std(O[a], O[b]); base_f.append(roc_auc_score(y[b], lr(Xa, y[a]).decision_function(Xb)))
base_f = np.array(base_f); print(f"L2 stack {base_f.mean():.5f}", flush=True)
# 2 hierarchical
cols = list(Odf.columns)
fam = lambda c: "lm" if re.search(r"gpt2|mlm|lm7|g26|megayak_5f_lm|masaya|lm_dgpt|gp2?$|^gp|qgen|tl$", c) else ("nn" if re.search(r"mlp|realmlp|tabm|gbn|qcnn|resmlp|nn_|tabpack|yk_", c, re.I) else ("tree" if re.search(r"lgb|xgb|cat|gb_|gbx|gbc|tree|bag|stump|ebm", c, re.I) else "other"))
fams = {}; [fams.setdefault(fam(c), []).append(i) for i, c in enumerate(cols)]; print("families:", {k: len(v) for k, v in fams.items()})
h_f = []
for a, b in F:
    Xa, Xb = std(O[a], O[b]); FA = np.zeros((len(a), len(fams))); FB = np.zeros((len(b), len(fams)))
    for j, (k, idx) in enumerate(fams.items()):
        for ia, ib in StratifiedKFold(4, shuffle=True, random_state=2).split(Xa, y[a]): FA[ib, j] = lr(Xa[ia][:, idx], y[a][ia]).decision_function(Xa[ib][:, idx])
        FB[:, j] = lr(Xa[:, idx], y[a]).decision_function(Xb[:, idx])
    h_f.append(roc_auc_score(y[b], lr(FA, y[a], C=1.0).decision_function(FB)))
h_f = np.array(h_f); print(f"[2] hierarchical family stack {h_f.mean():.5f} better {sum(h_f > base_f)}/5", flush=True)
# 3 interactions
auc = {c: roc_auc_score(y, Odf[c]) for c in cols}; top = [cols.index(c) for c in sorted(auc, key=auc.get, reverse=True)[:8]]
i_f = []
for a, b in F:
    Xa, Xb = std(O[a], O[b]); P = [(i, j) for k, i in enumerate(top) for j in top[k + 1:]]
    Ia = np.column_stack([Xa] + [Xa[:, i] * Xa[:, j] for i, j in P]); Ib = np.column_stack([Xb] + [Xb[:, i] * Xb[:, j] for i, j in P])
    Ia, Ib = std(Ia, Ib); i_f.append(roc_auc_score(y[b], lr(Ia, y[a]).decision_function(Ib)))
i_f = np.array(i_f); print(f"[3] interaction stack {i_f.mean():.5f} better {sum(i_f > base_f)}/5", flush=True)
# 4 elastic net
for l1r in (0.1, 0.3):
    e_f = []
    for a, b in F:
        Xa, Xb = std(O[a], O[b]); e_f.append(roc_auc_score(y[b], LogisticRegression(C=0.03, penalty="elasticnet", l1_ratio=l1r, solver="saga", max_iter=300, tol=1e-4).fit(Xa, y[a]).decision_function(Xb)))
    e_f = np.array(e_f); print(f"[4] elastic-net l1_ratio {l1r}: {e_f.mean():.5f} better {sum(e_f > base_f)}/5", flush=True)
# 5 median component
Z = (O - O.mean(0)) / O.std(0); med = lg(R(np.median(Z, 1)))
cands = [(w, (1 - w) * v18 + w * med) for w in (0.0, 0.05, 0.1, 0.2)]; m, b5, picks = nested(cands, b18)
print(f"[5] median component: median alone {fm(med).mean():.5f}; nested {m:.5f} better {b5}/5 picks {picks}")
