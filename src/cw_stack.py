"""30 Nov: class-weighted LR stacker on the 301-col combo pool (positive weight 3 / 10) - log-loss with up-weighted frauds
focuses the stacker on ranking frauds vs nearby legit rows. Stack CV vs unweighted 0.952785; then v76 recipe with it."""
import numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
exec(open("src/combo_all.py").read().split('exec("tr = pd.read_csv')[0])
X = O.values; base = fm(np.load("oof/stack_combo_all_oof.npy")); print("unweighted", base.mean().round(6), flush=True)
for w in [3, 10]:
    oof = np.zeros(n)
    for a, b in F:
        mu, sd = X[a].mean(0), X[a].std(0) + 1e-9
        oof[b] = LogisticRegression(C=0.03, max_iter=5000, tol=1e-8, class_weight={0: 1, 1: w}).fit((X[a] - mu) / sd, y[a]).decision_function((X[b] - mu) / sd)
    r_ = fm(oof); print(f"pos weight {w}: {r_.mean():.6f} ({(r_.mean()-base.mean())*1e5:+.2f}, {(r_>base).sum()}/5)", flush=True); np.save(f"oof/stack_combo_cw{w}_oof.npy", oof)
