"""Ideas from real bank fraud systems + calibration literature, tested on the CLEAN stack (honest CV):
(1) unsupervised anomaly score (IsolationForest on train+test, label-free) as an extra input to a 2nd-stage LR;
(2) 'behavioural baseline' deviations (amount vs balance, amount vs typical amount of same merchant_category/card_type);
(3) partitioned calibration (arXiv 2202.04837): per-segment Platt (score x segment one-hot) learned on other folds."""
import numpy as np, pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.linear_model import LogisticRegression
src = open("src/lam_scaling.py").read(); exec(src.split("lams = ")[0])
s_cl = np.load("cache/s_clean_oof.npy"); base = fm(s_cl); print(f"clean {base.mean():.5f}", flush=True)
tr = pd.read_csv("data/train.csv"); te = pd.read_csv("data/test.csv"); A = pd.concat([tr.drop(columns="is_fraud"), te], ignore_index=True)
num = [c for c in A.columns if c != "id" and pd.api.types.is_numeric_dtype(A[c]) and A[c].dtype != bool]
iso = IsolationForest(n_estimators=300, max_samples=512, random_state=0, n_jobs=4).fit(A[num]).score_samples(A[num])[:n]
from sklearn.metrics import roc_auc_score
print("isolation alone AUC", round(roc_auc_score(y, -iso), 4), flush=True)
amt = A["amount_usd"].values[:n]; bal = A["account_balance_usd"].values[:n]
dev = {"amt/bal": np.log1p(amt) - np.log1p(bal)}
for g in ["merchant_category", "card_type", "device_type", "channel"]:
    med = A.groupby(g)["amount_usd"].transform("median").values[:n]; dev[f"amt-vs-{g}"] = np.log1p(amt) - np.log1p(med)
def stage2(extra, inter=True):
    oof = np.zeros(n)
    for a, b in F:
        Z = np.column_stack([s_cl] + [e for e in extra] + ([s_cl * e for e in extra] if inter else []))
        mu, sd = Z[a].mean(0), Z[a].std(0) + 1e-9; oof[b] = LogisticRegression(C=1.0, max_iter=2000).fit((Z[a] - mu) / sd, y[a]).decision_function((Z[b] - mu) / sd)
    return fm(oof)
ref = stage2([], False); print(f"2nd-stage ref (score only) {ref.mean():.5f}", flush=True)
for nm, e in [("isolation", iso)] + list(dev.items()):
    f = stage2([e]); print(f"{nm:22s} {(f.mean() - ref.mean())*1e5:+5.1f}e-5 ({sum(f > ref)}/5)", flush=True)
for g in ["merchant_category", "card_type", "auth_method", "channel", "device_type"]:
    D = pd.get_dummies(A[g].values[:n]).values.astype(float).T; f = stage2(list(D)); print(f"partitioned Platt by {g:18s} {(f.mean() - ref.mean())*1e5:+5.1f}e-5 ({sum(f > ref)}/5)", flush=True)
