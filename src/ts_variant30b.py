"""Build two-stage OOF stack variant: args q C -> cache/ts/q{q}_C{C}.npy (stage-2 re-scored top region, scale aligned)."""
import sys, numpy as np, pandas as pd
from scipy.stats import rankdata
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
q, Cc = float(sys.argv[1]), float(sys.argv[2])
import os; X = np.load("cache/O_all.npy").astype(np.float64)[:, :int(os.environ.get("NCOL", 301))]
y = pd.read_csv("data/train.csv", usecols=["is_fraud"]).is_fraud.astype(int).values
F = list(StratifiedKFold(5, shuffle=True, random_state=42).split(np.zeros(len(y)), y))
lgr = lambda v: (lambda r: np.log(r / (1 - r)))((rankdata(v) - 0.5) / len(v))
S1 = lgr(np.load("oof/stack_combo_all_oof.npy")); s = S1.copy()
for a, b in F:
    t = np.quantile(S1[a], q); a2 = a[S1[a] >= t]; b2 = b[S1[b] >= t]
    mu, sd = X[a2].mean(0), X[a2].std(0) + 1e-9; m = LogisticRegression(C=Cc, max_iter=3000, tol=1e-6).fit((X[a2] - mu) / sd, y[a2])
    A_ = np.polyfit(m.decision_function((X[a2] - mu) / sd), S1[a2], 1); s[b2] = np.polyval(A_, m.decision_function((X[b2] - mu) / sd))
np.save(f"cache/ts/q{q}_C{Cc}" + os.environ.get("TAG", "") + ".npy", s); print("done", q, Cc, flush=True)
