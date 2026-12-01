"""MLP v2: categorical embeddings + PLR (periodic) numeric embeddings, RealMLP/TabM-style. Same folds as GBDTs.
Usage: python src/train_mlp.py [--folds 0,1,..] [--epochs 8] [--seed 0] [--name mlp]"""
import sys, time, argparse, warnings, numpy as np, pandas as pd, torch, torch.nn as nn
from sklearn.preprocessing import QuantileTransformer
from sklearn.metrics import roc_auc_score
sys.path.insert(0, "src"); from features import *
warnings.filterwarnings("ignore")
ap = argparse.ArgumentParser(); ap.add_argument("--folds", default="0,1,2,3,4"); ap.add_argument("--epochs", type=int, default=8)
ap.add_argument("--seed", type=int, default=0); ap.add_argument("--name", default="mlp"); ap.add_argument("--bs", type=int, default=1024); ap.add_argument("--dte", action="store_true"); ap.add_argument("--k", type=int, default=16); ap.add_argument("--d", type=int, default=8); ap.add_argument("--sigma", type=float, default=0.5); ap.add_argument("--lr", type=float, default=2e-3)
args = ap.parse_args()
dev = torch.device("mps" if torch.backends.mps.is_available() else "cpu")

tr, te, y, _ = load()
tr, te = add_basic(tr), add_basic(te)
EMB = CAT_STR + ["txn_count_last_24h", "cvv_retry_count", "prior_disputes", "time_of_day_hour", "day_of_week",
                 "card_age_months", "customer_age", "risk_flags"]
NUMF = [c for c in tr.columns if c not in ["id"] + CAT_STR]
full = pd.concat([tr, te])
cat_idx = np.stack([pd.Categorical(full[c].astype(str)).codes for c in EMB], 1).astype(np.int64)
cards = [int(cat_idx[:, i].max()) + 1 for i in range(len(EMB))]
qt = QuantileTransformer(n_quantiles=1000, output_distribution="normal", subsample=10**6, random_state=0)
num = qt.fit_transform(full[NUMF].astype(float).values).astype(np.float32)
n = len(tr); Ctr, Cte, Ntr, Nte = cat_idx[:n], cat_idx[n:], num[:n], num[n:]

def dte_block(f):
    from digit_te import load_fold
    A, B, T = (d.values for d in load_fold(f))
    lg = lambda v: np.log(np.clip(v, 1e-5, 1 - 1e-5) / (1 - np.clip(v, 1e-5, 1 - 1e-5)))
    A, B, T = lg(A), lg(B), lg(T); mu, sd = A.mean(0), A.std(0) + 1e-6
    return [((v - mu) / sd).astype(np.float32) for v in (A, B, T)]

class PLR(nn.Module):
    """Periodic embeddings: x -> [cos(2pi c x), sin(2pi c x)] -> per-feature linear -> ReLU."""
    def __init__(s, nf, k, d, sigma):
        super().__init__()
        s.c = nn.Parameter(torch.randn(nf, k) * sigma)
        s.w = nn.Parameter(torch.randn(nf, 2 * k, d) / (2 * k) ** 0.5); s.b = nn.Parameter(torch.zeros(nf, d))
    def forward(s, x):
        v = 2 * np.pi * s.c[None] * x[..., None]
        v = torch.cat([torch.cos(v), torch.sin(v)], -1)
        return torch.relu(torch.einsum("bfk,fkd->bfd", v, s.w) + s.b).flatten(1)

class Net(nn.Module):
    def __init__(s, nnum):
        super().__init__()
        s.embs = nn.ModuleList([nn.Embedding(k, min(16, (k + 1) // 2 + 1)) for k in cards])
        s.plr = PLR(nnum, args.k, args.d, args.sigma)
        d = sum(e.embedding_dim for e in s.embs) + nnum * args.d + nnum
        s.mlp = nn.Sequential(nn.Linear(d, 512), nn.BatchNorm1d(512), nn.SiLU(), nn.Dropout(0.25),
                              nn.Linear(512, 256), nn.BatchNorm1d(256), nn.SiLU(), nn.Dropout(0.25),
                              nn.Linear(256, 64), nn.BatchNorm1d(64), nn.SiLU(), nn.Dropout(0.1), nn.Linear(64, 1))
    def forward(s, c, x):
        return s.mlp(torch.cat([e(c[:, i]) for i, e in enumerate(s.embs)] + [s.plr(x), x], 1)).squeeze(1)

def predict(m, C, X):
    m.eval(); out = []
    with torch.no_grad():
        for i in range(0, len(C), 8192):
            out.append(torch.sigmoid(m(torch.from_numpy(C[i:i+8192]).to(dev), torch.from_numpy(X[i:i+8192]).to(dev))).cpu().numpy())
    return np.concatenate(out)

fold_ids = [int(f) for f in args.folds.split(",")]
oof = np.full(n, np.nan); pt = np.zeros(len(te)); t0 = time.time()
for f, (a, b) in enumerate(folds(y)):
    if f not in fold_ids: continue
    torch.manual_seed(args.seed * 100 + f); rng = np.random.default_rng(args.seed * 100 + f)
    Na_, Nb_, Nt_ = Ntr[a], Ntr[b], Nte
    if args.dte:
        DA, DB, DT = dte_block(f); Na_, Nb_, Nt_ = np.hstack([Na_, DA]), np.hstack([Nb_, DB]), np.hstack([Nt_, DT])
    m = Net(Na_.shape[1]).to(dev)
    opt = torch.optim.AdamW(m.parameters(), lr=args.lr, weight_decay=1e-4)
    steps = args.epochs * (len(a) // args.bs)
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=steps, pct_start=0.2)
    lossf = nn.BCEWithLogitsLoss()
    Ca, Na, ya = torch.from_numpy(Ctr[a]), torch.from_numpy(Na_), torch.from_numpy(y[a].astype(np.float32))
    best, best_state = -1, None
    for ep in range(args.epochs):
        m.train(); perm = torch.from_numpy(rng.permutation(len(a)))
        for i in range(len(a) // args.bs):
            idx = perm[i*args.bs:(i+1)*args.bs]
            loss = lossf(m(Ca[idx].to(dev), Na[idx].to(dev)), ya[idx].to(dev))
            opt.zero_grad(); loss.backward(); opt.step(); sch.step()
        pb = predict(m, Ctr[b], Nb_); auc = roc_auc_score(y[b], pb)
        print(f"  fold {f} ep {ep}: AUC {auc:.5f} ({time.time()-t0:.0f}s)", flush=True)
        if auc > best: best, best_state, best_pb = auc, {k: v.clone() for k, v in m.state_dict().items()}, pb
    m.load_state_dict(best_state); oof[b] = best_pb; pt += predict(m, Cte, Nt_) / len(fold_ids)
    print(f"fold {f}: best AUC {best:.5f}", flush=True)
mask = ~np.isnan(oof)
print(f"{args.name} CV AUC ({len(fold_ids)} folds): {roc_auc_score(y[mask], oof[mask]):.5f}")
if len(fold_ids) == 5:
    np.save(f"oof/{args.name}_oof.npy", oof); np.save(f"oof/{args.name}_test.npy", pt)
