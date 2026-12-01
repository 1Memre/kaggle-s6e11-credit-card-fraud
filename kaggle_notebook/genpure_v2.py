# %% [markdown]
# # S6E11 | GenPure v2: digit-aware generative transformer
# v2 change: every decimal column is split into TWO tokens, the integer part and the decimal digits (cents),
# because the fraud signal in this data hides in the digits (target encoding of cents/integer parts was our best GBM feature).
# Each row becomes one token per column (its value as written; values seen < 3 times share a quantile-bin token). A causal
# transformer learns P(label, features): the label first, then the 24 columns in a fresh random order every batch.
# Score = Bayes log-odds: log P(y=1, x) - log P(y=0, x), combined over K fixed column orders with log-mean-exp.
# Idea: 7th place S6E10 ("GenPure"); target-first recipe: Chris Deotte. Fixed epochs (no early stopping on the scored fold),
# so the OOF is honest. Folds: StratifiedKFold(5, shuffle=True, random_state=42).
# Outputs in /kaggle/working: gp2_oof_f{k}.npy / gp2_test_f{k}.npy, and gp2_oof.npy / gp2_test.npy once all folds exist.
# Settings: Accelerator = GPU (T4). Internet is NOT needed (nothing is downloaded).

# %%
import os, glob, time, math, numpy as np, pandas as pd, torch, torch.nn as nn, torch.nn.functional as F
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score

SMOKE = False             # True = quick check on a small subset first
FOLDS = [0, 1, 2, 3, 4]
EPOCHS = 24               # fixed number of epochs (honest OOF)
BATCH, LR, WD = 1024, 1e-3, 0.01
D, LAYERS, HEADS, DROP = 256, 6, 8, 0.1
K_ORDERS = 8              # fixed column orders at scoring time
SEED = 0
OUT = "/kaggle/working"
dev = "cuda" if torch.cuda.is_available() else "cpu"
torch.manual_seed(SEED); np.random.seed(SEED)

def find(name):
    hits = sorted(glob.glob(f"/kaggle/input/**/{name}", recursive=True)); assert hits, name; return hits[0]

tr = pd.read_csv(find("train.csv"), dtype=str, keep_default_na=False)
te = pd.read_csv(find("test.csv"), dtype=str, keep_default_na=False)
y = tr["is_fraud"].astype(float).astype(int).values
# v2: split each decimal column into integer-part and decimal-digit columns (e.g. 61.16 -> "61" + "16"; 1.2 -> "1" + "20")
for c in [c for c in tr.columns if c not in ("id", "is_fraud")]:
    both = pd.concat([tr[c], te[c]], ignore_index=True)
    if pd.to_numeric(both, errors="coerce").notna().all() and both.str.contains(".", regex=False).any():
        nd = both.str.split(".").str[1].fillna("").str.len().max()
        for d in (tr, te):
            p = d[c].str.split(".", n=1)
            d[c + "_frac"] = p.str[1].fillna("").str.ljust(nd, "0")
            d[c] = p.str[0]
COLS = [c for c in tr.columns if c not in ("id", "is_fraud")]; C = len(COLS); NTR = len(tr)
print(tr.shape, te.shape, "device", dev)

# %%
# Vocabulary: global ids 0 = BOS, 1 = label 0, 2 = label 1, then each column's values in its own block.
codes = np.zeros((NTR + len(te), C), np.int64); sizes, offs, V = [], [], 3
for j, c in enumerate(COLS):
    allv = pd.concat([tr[c], te[c]], ignore_index=True)
    vc = allv.map(allv.value_counts()).values
    num = pd.to_numeric(allv, errors="coerce")
    key = allv.values.astype(object)
    if num.notna().all() and (vc < 3).any():                       # rare numeric values -> 64 quantile-bin tokens
        q = pd.qcut(num.rank(method="first"), 64, labels=False).astype(int).values
        key = np.where(vc < 3, np.char.add("BIN", q.astype(str)), key)
    cj, uniq = pd.factorize(pd.Series(key))
    codes[:, j] = cj; sizes.append(len(uniq)); offs.append(V); V += len(uniq)
OFFS = torch.tensor(offs, device=dev)
CODES = torch.from_numpy(codes).to(dev)                              # local index within each column
print("vocab", V, "column sizes", dict(zip(COLS, sizes)))

class GenPure(nn.Module):
    def __init__(s):
        super().__init__()
        s.tok = nn.Embedding(V, D); s.nxt = nn.Embedding(C + 1, D); s.pos = nn.Embedding(C + 2, D)   # nxt: which column comes next (C = label)
        layer = nn.TransformerEncoderLayer(D, HEADS, 4 * D, DROP, activation="gelu", batch_first=True, norm_first=True)
        s.enc = nn.TransformerEncoder(layer, LAYERS, enable_nested_tensor=False); s.ln = nn.LayerNorm(D)
        s.heads = nn.ModuleList([nn.Linear(D, n) for n in sizes]); s.lab = nn.Linear(D, 2)
    def logp(s, rows, lab, perm):
        """Per-row log P(label=lab, features) for column order perm (B, C). rows: (B,) row indices; lab: (B,) 0/1."""
        B = len(rows)
        feat_local = CODES[rows].gather(1, perm)                        # (B, C) local codes in sequence order
        feat_glob = feat_local + OFFS[perm]
        x = torch.cat([torch.zeros(B, 1, dtype=torch.long, device=dev), (1 + lab)[:, None], feat_glob[:, :C - 1]], 1)  # (B, C+1)
        nxt = torch.cat([torch.full((B, 1), C, device=dev), perm], 1)                                                  # (B, C+1)
        L = x.shape[1]
        h = s.tok(x) + s.nxt(nxt) + s.pos(torch.arange(L, device=dev))[None]
        mask = torch.triu(torch.full((L, L), float("-inf"), device=dev), 1)
        h = s.ln(s.enc(h, mask=mask, is_causal=True))
        out = F.log_softmax(s.lab(h[:, 0]).float(), -1).gather(1, lab[:, None])[:, 0]       # log P(label)
        inv = perm.argsort(1)                                                               # position of each column in the sequence
        for j in range(C):
            hj = h[torch.arange(B, device=dev), inv[:, j] + 1]                              # hidden state that predicts column j
            out = out + F.log_softmax(s.heads[j](hj).float(), -1).gather(1, CODES[rows, j][:, None])[:, 0]
        return out

@torch.no_grad()
def score(model, rows_np, k_orders, seed):
    model.eval(); g = torch.Generator(device=dev).manual_seed(seed)
    perms = [torch.rand(1, C, generator=g, device=dev).argsort(1) for _ in range(k_orders)]
    res = np.zeros(len(rows_np))
    for i in range(0, len(rows_np), 4096):
        rows = torch.from_numpy(rows_np[i:i + 4096]).to(dev); B = len(rows); lp = {0: [], 1: []}
        for p in perms:
            for lab in (0, 1):
                with torch.autocast(dev, dtype=torch.float16, enabled=dev == "cuda"):
                    lp[lab].append(model.logp(rows, torch.full((B,), lab, device=dev), p.expand(B, C)))
        l1 = torch.logsumexp(torch.stack(lp[1]), 0); l0 = torch.logsumexp(torch.stack(lp[0]), 0)
        res[i:i + B] = (l1 - l0).cpu().numpy()                                            # log-mean-exp: the 1/K cancels
    return res

# %%
FOLD_SPLITS = list(StratifiedKFold(5, shuffle=True, random_state=42).split(np.zeros(NTR), y))
Y = torch.from_numpy(y).to(dev); test_rows = np.arange(NTR, NTR + len(te))
for f in FOLDS:
    if os.path.exists(f"{OUT}/gp2_test_f{f}.npy"): print(f"fold {f}: done already"); continue
    a, b = FOLD_SPLITS[f]
    if SMOKE: rs = np.random.RandomState(0); a = rs.choice(a, 40000, replace=False); b = rs.choice(b, 10000, replace=False)
    torch.manual_seed(SEED * 100 + f); t0 = time.time()
    model = GenPure().to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WD)
    steps = EPOCHS * (len(a) // BATCH); sched = torch.optim.lr_scheduler.OneCycleLR(opt, LR, total_steps=steps, pct_start=0.05)
    scaler = torch.amp.GradScaler(enabled=dev == "cuda"); A = torch.from_numpy(a).to(dev)
    for ep in range(EPOCHS):
        model.train(); idx = A[torch.randperm(len(A), device=dev)]; tot = 0.0
        for i in range(0, len(idx) - BATCH + 1, BATCH):
            rows = idx[i:i + BATCH]; perm = torch.rand(BATCH, C, device=dev).argsort(1)
            with torch.autocast(dev, dtype=torch.float16, enabled=dev == "cuda"):
                loss = -model.logp(rows, Y[rows], perm).mean() / (C + 1)
            opt.zero_grad(set_to_none=True); scaler.scale(loss).backward(); scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(model.parameters(), 1.0); scaler.step(opt); scaler.update(); sched.step(); tot += loss.item()
        print(f"fold {f} epoch {ep + 1}/{EPOCHS} loss/token {tot / max(1, len(idx) // BATCH):.4f} ({(time.time() - t0) / 60:.1f} min)", flush=True)
    oof = score(model, b, K_ORDERS, 1000 + f)
    print(f"fold {f}: OOF AUC {roc_auc_score(y[b], oof):.5f} ({(time.time() - t0) / 60:.1f} min)", flush=True)
    if SMOKE: break
    np.save(f"{OUT}/gp2_oof_f{f}.npy", oof.astype(np.float32))
    np.save(f"{OUT}/gp2_test_f{f}.npy", score(model, test_rows, K_ORDERS, 2000 + f).astype(np.float32))
    print(f"fold {f}: saved ({(time.time() - t0) / 60:.1f} min)", flush=True)
    del model, opt; torch.cuda.empty_cache() if dev == "cuda" else None

# %%
if not SMOKE and all(os.path.exists(f"{OUT}/gp2_test_f{f}.npy") for f in range(5)):
    oof = np.zeros(NTR); tst = np.zeros(len(te))
    for f, (a, b) in enumerate(FOLD_SPLITS):
        oof[b] = np.load(f"{OUT}/gp2_oof_f{f}.npy"); tst += np.load(f"{OUT}/gp2_test_f{f}.npy") / 5
    np.save(f"{OUT}/gp2_oof.npy", oof.astype(np.float32)); np.save(f"{OUT}/gp2_test.npy", tst.astype(np.float32))
    print("5-fold OOF AUC", round(roc_auc_score(y, oof), 5))
