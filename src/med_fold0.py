"""GPT-2 medium (3 epochs, Kaggle T4) fold-0 member: does it add to the stack on fold 0?
Inner 5-fold CV on the fold-0 held-out rows: LR on [v32 mix pieces] with / without the medium score."""
import sys, numpy as np, pandas as pd
from scipy.special import logsumexp
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score
sys.path.insert(0, "src"); from features import folds
y = pd.read_csv("data/train.csv", usecols=["is_fraud"]).is_fraud.astype(int).values; F = folds(y); a, b = F[0]
ll = np.load("ext/med/oof_0.npy"); print("oof shape", ll.shape, "fold0 rows", len(b))
med = logsumexp(ll[:, :, 1], 1) - logsumexp(ll[:, :, 0], 1); yb = y[b]
print("medium fold0 AUC", round(roc_auc_score(yb, med), 6))
O = pd.read_parquet("cache/stack_O.parquet").astype(np.float64).iloc[b]
for c in ["mlm", "gpt2", "g26"]: print(f"corr medium vs {c}: {np.corrcoef(med, O[c].values)[0,1]:.4f}")
lg = lambda p: np.log(np.clip(p, 1e-9, 1 - 1e-9) / (1 - np.clip(p, 1e-9, 1 - 1e-9)))
s32 = np.load("oof/stack_v32_oof.npy")[b]
def icv(X, C=0.03, reps=3):
    res = []
    for r in range(reps):
        oof = np.zeros(len(yb))
        for ia, ib in StratifiedKFold(5, shuffle=True, random_state=r).split(X, yb):
            mu, sd = X[ia].mean(0), X[ia].std(0) + 1e-9
            oof[ib] = LogisticRegression(C=C, max_iter=5000).fit((X[ia] - mu) / sd, yb[ia]).decision_function((X[ib] - mu) / sd)
        res.append(roc_auc_score(yb, oof))
    return np.mean(res)
base = icv(s32[:, None]); plus = icv(np.column_stack([s32, med]))
print(f"[v32 stack] {base:.6f} -> +medium {plus:.6f}  diff {(plus-base)*1e5:+.2f}e-5")
X0 = O.values; b2 = icv(X0); p2 = icv(np.column_stack([X0, med]))
print(f"[176 members] {b2:.6f} -> +medium {p2:.6f}  diff {(p2-b2)*1e5:+.2f}e-5")
X1 = np.column_stack([O[["mlm","gpt2","g26"]].values, s32]); b3 = icv(X1); p3 = icv(np.column_stack([X1, med]))
print(f"[v32 + 3 small LMs] {b3:.6f} -> +medium {p3:.6f}  diff {(p3-b3)*1e5:+.2f}e-5")
