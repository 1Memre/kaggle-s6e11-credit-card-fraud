"""AUC-maximizing stacker (pairwise logistic on fraud-minus-normal member differences) vs plain L2 logistic stack.
Uses cache/stack_O.parquet (126 members, from stack_wide --save). Usage: python src/stack_aucmax.py [NPAIRS=400000] [C=0.01]"""
import sys, numpy as np, pandas as pd, warnings
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from scipy.stats import rankdata
sys.path.insert(0, "src"); from features import folds
warnings.filterwarnings("ignore")
arg = lambda k, d: type(d)(next((a.split("=")[1] for a in sys.argv if a.startswith(k + "=")), d))
NP, C = arg("NPAIRS", 400000), arg("C", 0.01); CL, CP = arg("CL", C), arg("CP", C)
O = pd.read_parquet("cache/stack_O.parquet").values.astype(np.float64)
y = pd.read_csv("data/train.csv", usecols=["is_fraud"]).is_fraud.astype(int).values
rng = np.random.RandomState(0); res = {"lr": [], "pair": [], "mix": []}
for k, (a, b) in enumerate(folds(y)):
    mu, sd = O[a].mean(0), O[a].std(0) + 1e-9; Xa, Xb = (O[a] - mu) / sd, (O[b] - mu) / sd
    lr = LogisticRegression(C=CL, max_iter=5000, tol=1e-8).fit(Xa, y[a]); p_lr = lr.decision_function(Xb)
    pos, neg = np.where(y[a] == 1)[0], np.where(y[a] == 0)[0]
    D = Xa[rng.choice(pos, NP)] - Xa[rng.choice(neg, NP)]
    X2 = np.vstack([D, -D]); y2 = np.r_[np.ones(NP), np.zeros(NP)]
    pr = LogisticRegression(C=CP, fit_intercept=False, max_iter=5000, tol=1e-8).fit(X2, y2); p_pr = Xb @ pr.coef_[0]
    rk = lambda v: rankdata(v) / len(v)
    for n, p in [("lr", p_lr), ("pair", p_pr), ("mix", rk(p_lr) + rk(p_pr))]: res[n].append(roc_auc_score(y[b], p))
    print(f"fold {k}: lr {res['lr'][-1]:.5f} pair {res['pair'][-1]:.5f} mix {res['mix'][-1]:.5f}", flush=True)
for n, v in res.items(): print(f"{n:5s} fold-mean {np.mean(v):.5f}  better-than-lr {sum(x > z for x, z in zip(v, res['lr']))}/5")
