# %% [markdown]
# # S6E11 | GPT-2 "target-last" classifier (the Detective)
# Each row is written as text, "column is value, ...", with the columns in a fresh random order, and the label LAST:
# `... , is_fraud is True`. GPT-2 is fine-tuned to predict that last token; the score is logit(True) - logit(False).
# Recipe: Chris Deotte, S6E10 1st place ("Tabular LLM #1: target last"). Folds: StratifiedKFold(5, shuffle=True, random_state=42).
# Outputs (in /kaggle/working): tl_oof_f{k}.npy (held-out rows of fold k, in train.csv order of those rows), tl_test_f{k}.npy,
# and, once all folds exist, tl_oof.npy / tl_test.npy (test = mean of the fold models).
#
# Settings: Accelerator = GPU (T4 or P100), Internet = ON (to download GPT-2 from Hugging Face).

# %%
import os, glob, time, math, numpy as np, pandas as pd, torch, torch.nn.functional as F
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score
from transformers import GPT2TokenizerFast, GPT2LMHeadModel

SMOKE = False            # True = quick check on a small subset (~5 min) before the real run
FOLDS = [0, 1, 2, 3, 4]  # split across sessions if needed, e.g. [0, 1, 2] then [3, 4]
EPOCHS = 1               # one pass over the fold's training rows
TRAIN_N = 150000         # light version: train on a random 150k of the fold's training rows (None = all ~560k)
BATCH, LR, WARMUP = 32, 5e-5, 200
K_SCORE = 1              # random column orders averaged at scoring time (light version: 1)
SEED = 42
OUT = "/kaggle/working"
dev = "cuda"
torch.manual_seed(SEED); np.random.seed(SEED)

def find(name):
    hits = sorted(glob.glob(f"/kaggle/input/**/{name}", recursive=True))
    assert hits, name
    return hits[0]

tr = pd.read_csv(find("train.csv"), dtype=str, keep_default_na=False)
te = pd.read_csv(find("test.csv"), dtype=str, keep_default_na=False)
y = tr["is_fraud"].astype(float).astype(int).values
COLS = [c for c in tr.columns if c not in ("id", "is_fraud")]
print(tr.shape, te.shape, "fraud rate", y.mean().round(4), "cols", len(COLS))

# %%
# Pre-tokenize every distinct "column is value," piece once. Pieces start with a space and end with a comma, so a row is just
# the concatenation of its pieces in any order: " amount_usd is 61.16, hours_since_last_txn is 9.77, ... is_fraud is"
tok = GPT2TokenizerFast.from_pretrained("gpt2")
PIECES, CODES = [], []
for c in COLS:
    allv = pd.concat([tr[c], te[c]], ignore_index=True)
    codes, uniq = pd.factorize(allv)
    PIECES.append([tok.encode(f" {c} is {v},") for v in uniq])
    CODES.append(codes.astype(np.int32))
CODES = np.stack(CODES, 1)                       # (n_train + n_test, n_cols)
SUFFIX = tok.encode(" is_fraud is")
T_ID, F_ID = tok.encode(" True")[0], tok.encode(" False")[0]
NTR = len(tr)
print("example row:", tok.decode(sum((PIECES[j][CODES[0, j]] for j in range(len(COLS))), []) + SUFFIX))

def build(rows, rng):
    """Token ids for global row indices (train rows 0..NTR-1, test rows NTR..), columns in a random order per row."""
    seqs = []
    for r in rows:
        order = rng.permutation(len(COLS))
        ids = []
        for j in order: ids += PIECES[j][CODES[r, j]]
        seqs.append(ids + SUFFIX)
    L = max(map(len, seqs))
    x = np.full((len(seqs), L), tok.eos_token_id, np.int64); last = np.zeros(len(seqs), np.int64)
    for i, s in enumerate(seqs): x[i, :len(s)] = s; last[i] = len(s) - 1
    att = (np.arange(L)[None, :] <= last[:, None]).astype(np.int64)
    return torch.from_numpy(x).to(dev), torch.from_numpy(att).to(dev), torch.from_numpy(last).to(dev)

def label_logits(model, x, att, last):
    hs = model.transformer(input_ids=x, attention_mask=att).last_hidden_state   # (B, L, D)
    h = hs[torch.arange(len(last), device=dev), last]            # hidden state after "is_fraud is"
    w = model.lm_head.weight[[F_ID, T_ID]]                        # only the two label rows of the output layer
    return (h @ w.T).float()                                     # 2-way logits: False / True

@torch.no_grad()
def score(model, rows, k_orders, seed):
    model.eval(); res = np.zeros(len(rows), np.float64)
    for k in range(k_orders):
        rng = np.random.RandomState(seed + k)
        for i in range(0, len(rows), 256):
            x, att, last = build(rows[i:i + 256], rng)
            with torch.autocast("cuda", dtype=torch.float16):
                lg = label_logits(model, x, att, last)
            res[i:i + 256] += (lg[:, 1] - lg[:, 0]).cpu().numpy() / k_orders
    return res

# %%
FOLD_SPLITS = list(StratifiedKFold(5, shuffle=True, random_state=42).split(np.zeros(NTR), y))
test_rows = np.arange(NTR, NTR + len(te))
for f in FOLDS:
    if os.path.exists(f"{OUT}/tl_test_f{f}.npy"): print(f"fold {f}: done already"); continue
    a, b = FOLD_SPLITS[f]
    if SMOKE:
        rs = np.random.RandomState(0); a = rs.choice(a, 20000, replace=False); b = rs.choice(b, 5000, replace=False)
    elif TRAIN_N:
        a = np.random.RandomState(100 + f).choice(a, TRAIN_N, replace=False)   # held-out fold b stays complete
    t0 = time.time()
    model = GPT2LMHeadModel.from_pretrained("gpt2").to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0.0)
    scaler = torch.cuda.amp.GradScaler()
    steps = EPOCHS * (len(a) // BATCH); step = 0; rng = np.random.RandomState(SEED + f)
    ya = torch.from_numpy(y).to(dev)
    model.train()
    for ep in range(EPOCHS):
        perm = rng.permutation(a)
        for i in range(0, len(perm) - BATCH + 1, BATCH):
            rows = perm[i:i + BATCH]
            for g in opt.param_groups: g["lr"] = LR * min(1.0, (step + 1) / WARMUP) * max(0.0, 1 - step / steps)
            x, att, last = build(rows, rng)
            with torch.autocast("cuda", dtype=torch.float16):
                lg = label_logits(model, x, att, last)
            loss = F.cross_entropy(lg, ya[rows])
            opt.zero_grad(set_to_none=True); scaler.scale(loss).backward()
            scaler.unscale_(opt); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt); scaler.update(); step += 1
            if step % 1000 == 0: print(f"fold {f} step {step}/{steps} loss {loss.item():.4f} ({(time.time() - t0) / 60:.1f} min)", flush=True)
    oof = score(model, b, K_SCORE, 1000 + f)
    print(f"fold {f}: OOF AUC {roc_auc_score(y[b], oof):.5f} ({(time.time() - t0) / 60:.1f} min)", flush=True)
    if SMOKE: break
    np.save(f"{OUT}/tl_oof_f{f}.npy", oof.astype(np.float32))
    tst = score(model, test_rows, K_SCORE, 2000 + f)
    np.save(f"{OUT}/tl_test_f{f}.npy", tst.astype(np.float32))
    print(f"fold {f}: saved ({(time.time() - t0) / 60:.1f} min)", flush=True)
    del model, opt; torch.cuda.empty_cache()

# %%
# Combine when all five folds are present in /kaggle/working.
if not SMOKE and all(os.path.exists(f"{OUT}/tl_test_f{f}.npy") for f in range(5)):
    oof = np.zeros(NTR); tst = np.zeros(len(te))
    for f, (a, b) in enumerate(FOLD_SPLITS):
        oof[b] = np.load(f"{OUT}/tl_oof_f{f}.npy"); tst += np.load(f"{OUT}/tl_test_f{f}.npy") / 5
    np.save(f"{OUT}/tl_oof.npy", oof.astype(np.float32)); np.save(f"{OUT}/tl_test.npy", tst.astype(np.float32))
    print("5-fold OOF AUC", round(roc_auc_score(y, oof), 5))
