# %% [markdown]
# # S6E11 | GPT-2 "target-anywhere" generative classifier
# Recipe: Chris Deotte, S6E10 1st place ("Target anywhere" variant, best single model there; it stacks well with target-first LMs).
# * Start: a GReaT-style GPT-2 replica of the generator, fine-tuned on the ORIGINAL 20k rows (public dataset
#   dosomethingbetter/s6e11-gpt2-replica-best, CC0).
# * Text: GReaT format "col is value, col is value, ..." with ALL 25 fields (24 features + is_fraud) in a fresh random order per
#   row, so the label sits at a random position. Causal-LM loss on all tokens.
# * Score: for K random orders, log P(row with label 1) - log P(row with label 0); orders combined with logsumexp per label.
# * Two T4 GPUs: one worker process per GPU, folds split between them.
# Folds: StratifiedKFold(5, shuffle=True, random_state=42). Outputs in /kaggle/working: ta_oof_f{k}.npy, ta_test_f{k}.npy,
# and ta_oof.npy / ta_test.npy once all five folds exist (test = mean of fold models).
# Settings: Accelerator = GPU T4 x2. Inputs: competition data + dataset "s6e11-gpt2-replica-best". Internet not needed.

# %%
import os, sys, json, glob, time, subprocess, numpy as np

CFG = dict(
    SMOKE=False,          # True = short speed/sanity check (~10 min): 300 steps + 2000 scored rows on fold 0, prints projected hours
    FOLDS=[0, 1],         # this session's folds (one per GPU); later versions: [2, 3], then [4]
    EPOCHS=1.0,           # passes over the fold's ~560k training rows
    TRAIN_N=None,         # None = all fit rows of the fold
    BATCH=32, LR=5e-5, WARMUP=200,
    K_SCORE=2,            # random orders per row at scoring time
    MAX_TRAIN_MIN=270,    # per-fold training time guard (minutes); training stops early if reached
    SESSION_H=11.4,       # Kaggle stops a session at 12 h: test scoring uses fewer orders if needed to finish before this
    SEED=42,
    OUT=os.environ.get("TA_OUT", "/kaggle/working"),
    DATA=os.environ.get("TA_DATA", ""),          # folder with train.csv/test.csv ("" = search /kaggle/input)
    REPLICA=os.environ.get("TA_REPLICA", ""),    # folder with config.json + model.safetensors ("" = search /kaggle/input)
    TINY=bool(int(os.environ.get("TA_TINY", "0"))),  # local CPU test only: tiny random GPT-2 instead of the replica
)

WORKER = r'''
import os, sys, json, glob, time, math, numpy as np, pandas as pd, torch, torch.nn.functional as F
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score
from transformers import GPT2TokenizerFast, GPT2LMHeadModel, GPT2Config
C = json.loads(sys.argv[1]); FOLDS = json.loads(sys.argv[2])
dev = "cuda" if torch.cuda.is_available() else "cpu"; AMP = dev == "cuda"
torch.manual_seed(C["SEED"]); np.random.seed(C["SEED"])

def find(name, hint=""):
    if hint: return os.path.join(hint, name)
    hits = sorted(glob.glob(f"/kaggle/input/**/{name}", recursive=True)); assert hits, name; return hits[0]

tr = pd.read_csv(find("train.csv", C["DATA"]), dtype=str, keep_default_na=False)
te = pd.read_csv(find("test.csv", C["DATA"]), dtype=str, keep_default_na=False)
y = tr["is_fraud"].astype(float).astype(int).values
COLS = [c for c in tr.columns if c not in ("id", "is_fraud")]
rep = C["REPLICA"] or os.path.dirname(find("model.safetensors"))
tok = GPT2TokenizerFast(tokenizer_file=os.path.join(rep, "tokenizer.json")) if os.path.exists(os.path.join(rep, "tokenizer.json")) else GPT2TokenizerFast.from_pretrained(rep)
EOS = tok.eos_token_id if tok.eos_token_id is not None else 50256

def load_model():
    if C["TINY"]: return GPT2LMHeadModel(GPT2Config(n_layer=2, n_head=2, n_embd=64, vocab_size=50257)).to(dev)
    return GPT2LMHeadModel.from_pretrained(rep).to(dev)

# Pre-tokenize every distinct field once, in both GReaT forms: first field "col is v" and later fields ", col is v".
# GPT-2's pre-tokenizer splits at ", " so the concatenation equals tokenizing the whole row string.
NTR, NTE = len(tr), len(te); NF = len(COLS) + 1           # + label field
FIRST, LATER, CODES = [], [], []
for c in COLS:
    codes, uniq = pd.factorize(pd.concat([tr[c], te[c]], ignore_index=True))
    FIRST.append([tok.encode(f"{c} is {v}") for v in uniq]); LATER.append([tok.encode(f", {c} is {v}") for v in uniq])
    CODES.append(codes.astype(np.int32))
CODES = np.stack(CODES, 1)

def pick_label_words(model):
    """Replica's own label spelling: the candidate pair with the lowest LM loss on 512 training rows (labels as given)."""
    cands = [("0", "1"), ("False", "True"), ("0.0", "1.0")]; rs = np.random.RandomState(0); rows = rs.choice(NTR, 512, replace=False)
    best = None
    for w in cands:
        LF = [tok.encode(f"is_fraud is {w[k]}") for k in (0, 1)]; LL = [tok.encode(f", is_fraud is {w[k]}") for k in (0, 1)]
        ls = []
        for i in range(0, len(rows), 32):
            x, att, lab = batch_ids(rows[i:i + 32], y[rows[i:i + 32]], rs, LF, LL)
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16, enabled=AMP): ls.append(model(input_ids=x, attention_mask=att, labels=lab).loss.item())
        loss = float(np.mean(ls))
        print("label words", w, "replica loss", round(loss, 4), flush=True)
        if best is None or loss < best[0]: best = (loss, LF, LL, w)
    print("using label words", best[3], flush=True); return best[1], best[2]

def batch_ids(rows, labels, rng, LF, LL):
    seqs = []
    for r, lb in zip(rows, labels):
        order = rng.permutation(NF); ids = [EOS]
        for i, j in enumerate(order):
            if j == NF - 1: ids += (LF if i == 0 else LL)[lb]
            else: ids += (FIRST if i == 0 else LATER)[j][CODES[r, j]]
        seqs.append(ids)
    L = max(map(len, seqs)); x = np.full((len(seqs), L), EOS, np.int64); att = np.zeros((len(seqs), L), np.int64)
    for i, s in enumerate(seqs): x[i, :len(s)] = s; att[i, :len(s)] = 1
    lab = np.where(att == 1, x, -100); lab[:, 0] = -100
    t = lambda a: torch.from_numpy(a).to(dev)
    return t(x), t(att), t(lab)

def seq_logp(model, x, att):
    with torch.autocast("cuda", dtype=torch.float16, enabled=AMP):
        lg = model(input_ids=x, attention_mask=att).logits[:, :-1]
    lp = -F.cross_entropy(lg.float().transpose(1, 2), x[:, 1:], reduction="none")
    return (lp * att[:, 1:]).sum(1)

@torch.no_grad()
def score(model, rows, K, seed, LF, LL, B=32):
    model.eval(); out = np.zeros((K, 2, len(rows)))
    for k in range(K):
        for i in range(0, len(rows), B):
            rr = rows[i:i + B]
            st = np.random.RandomState(seed * 1000 + k * 7919 + i).get_state()
            for lb in (0, 1):            # same order for both labels: reset the generator state
                rng = np.random.RandomState(); rng.set_state(st)
                x, att, _ = batch_ids(rr, np.full(len(rr), lb), rng, LF, LL)
                out[k, lb, i:i + B] = seq_logp(model, x, att).cpu().numpy()
    lse = lambda a: a.max(0) + np.log(np.exp(a - a.max(0)).sum(0))
    return lse(out[:, 1]) - lse(out[:, 0])

SPL = list(StratifiedKFold(5, shuffle=True, random_state=42).split(np.zeros(NTR), y))
test_rows = np.arange(NTR, NTR + NTE)
for f in FOLDS:
    a, b = SPL[f]; t0 = time.time()
    if C["SMOKE"]: b = np.random.RandomState(0).choice(b, min(2000, len(b)), replace=False)
    elif C["TRAIN_N"]: a = np.random.RandomState(100 + f).choice(a, C["TRAIN_N"], replace=False)
    model = load_model(); LF, LL = pick_label_words(model)
    if C["SMOKE"]: print("fold", f, "replica zero-shot AUC on 2000 rows:", round(roc_auc_score(y[b], score(model, b, 1, 9, LF, LL)), 5), flush=True)
    opt = torch.optim.AdamW(model.parameters(), lr=C["LR"], weight_decay=0.0)
    scaler = torch.amp.GradScaler("cuda", enabled=AMP)
    steps = int(C["EPOCHS"] * len(a) // C["BATCH"]); limit = min(300, steps) if C["SMOKE"] else steps
    rng = np.random.RandomState(C["SEED"] + f); perm = np.concatenate([rng.permutation(a) for _ in range(int(math.ceil(C["EPOCHS"])))])
    model.train(); step = 0
    while step < limit:
        rows = perm[step * C["BATCH"]:(step + 1) * C["BATCH"]]
        for g in opt.param_groups: g["lr"] = C["LR"] * min(1.0, (step + 1) / C["WARMUP"]) * max(0.0, 1 - step / steps)
        x, att, lab = batch_ids(rows, y[rows], rng, LF, LL)
        with torch.autocast("cuda", dtype=torch.float16, enabled=AMP):
            loss = model(input_ids=x, attention_mask=att, labels=lab).loss
        opt.zero_grad(set_to_none=True); scaler.scale(loss).backward()
        scaler.unscale_(opt); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); scaler.step(opt); scaler.update(); step += 1
        el = (time.time() - t0) / 60
        if step % 500 == 0 or step == limit: print(f"fold {f} step {step}/{steps} loss {loss.item():.4f} ({el:.1f} min)", flush=True)
        if el > C["MAX_TRAIN_MIN"]: print(f"fold {f}: training time guard hit at step {step}/{steps}", flush=True); break
    t_train = time.time() - t0; t1 = time.time()
    oof = score(model, b, C["K_SCORE"], 1 + f, LF, LL)
    t_sc = time.time() - t1
    print(f"fold {f}: OOF AUC {roc_auc_score(y[b], oof):.5f} on {len(b)} rows ({(time.time() - t0) / 60:.1f} min)", flush=True)
    if C["SMOKE"]:
        tr_rate = step * C["BATCH"] / t_train; sc_rate = len(b) / t_sc; nfit = int(len(SPL[f][0]) * C["EPOCHS"])
        h = (nfit / tr_rate + (len(SPL[f][1]) + NTE) / sc_rate) / 3600
        print(f"SPEED train {tr_rate:.0f} rows/s, score {sc_rate:.0f} rows/s (K={C['K_SCORE']}) -> projected {h:.2f} h per full fold", flush=True)
        break
    np.save(f"{C['OUT']}/ta_oof_f{f}.npy", oof.astype(np.float32))
    rate = len(b) * C["K_SCORE"] / max(t_sc, 1.0)                  # row-orders per second
    left = C["DEADLINE"] - time.time() - 600
    kt = C["K_SCORE"] if NTE * C["K_SCORE"] / rate < left else 1
    print(f"fold {f}: test scoring with K={kt} (estimated {NTE * kt / rate / 60:.0f} min, {left / 60:.0f} min left)", flush=True)
    np.save(f"{C['OUT']}/ta_test_f{f}.npy", score(model, test_rows, kt, 101 + f, LF, LL).astype(np.float32))
    print(f"fold {f}: saved ({(time.time() - t0) / 60:.1f} min)", flush=True)
    del model, opt; torch.cuda.empty_cache() if AMP else None
'''

# %%
os.makedirs(CFG["OUT"], exist_ok=True); CFG["DEADLINE"] = time.time() + CFG["SESSION_H"] * 3600
wpath = os.path.join(CFG["OUT"], "ta_worker.py"); open(wpath, "w").write(WORKER)
ngpu = int(subprocess.run("nvidia-smi -L | wc -l", shell=True, capture_output=True, text=True).stdout.strip() or 0) if not CFG["TINY"] else 1
ngpu = max(1, ngpu); folds = [CFG["FOLDS"][0]] if CFG["SMOKE"] else CFG["FOLDS"]
jobs = [folds[g::ngpu] for g in range(ngpu) if folds[g::ngpu]]
print("GPUs", ngpu, "fold split", jobs, flush=True)
procs = []
for g, fl in enumerate(jobs):
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(g), TOKENIZERS_PARALLELISM="false", PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True")
    log = open(os.path.join(CFG["OUT"], f"ta_log_gpu{g}.txt"), "w")
    procs.append((subprocess.Popen([sys.executable, "-u", wpath, json.dumps(CFG), json.dumps(fl)], env=env, stdout=log, stderr=subprocess.STDOUT), log, g))
seen = {g: 0 for _, _, g in procs}
while True:
    time.sleep(5 if CFG["TINY"] else 60)
    for p, log, g in procs:
        lines = open(os.path.join(CFG["OUT"], f"ta_log_gpu{g}.txt")).read().splitlines()
        for ln in lines[seen[g]:]:
            if "Warning" not in ln and "warn" not in ln: print(f"[gpu{g}] {ln}", flush=True)
        seen[g] = len(lines)
    if all(p.poll() is not None for p, _, _ in procs): break
print("exit codes", [p.returncode for p, _, _ in procs])

# %%
# Combine when all five folds are present (put the first session's outputs in /kaggle/working, or combine locally).
import pandas as pd
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score
if not CFG["SMOKE"] and all(os.path.exists(f"{CFG['OUT']}/ta_test_f{f}.npy") for f in range(5)):
    tr = pd.read_csv(os.path.join(CFG["DATA"], "train.csv") if CFG["DATA"] else sorted(glob.glob("/kaggle/input/**/train.csv", recursive=True))[0], usecols=["is_fraud"])
    y = tr["is_fraud"].astype(int).values; oof = np.zeros(len(y)); tst = 0
    for f, (a, b) in enumerate(StratifiedKFold(5, shuffle=True, random_state=42).split(np.zeros(len(y)), y)):
        oof[b] = np.load(f"{CFG['OUT']}/ta_oof_f{f}.npy"); tst = tst + np.load(f"{CFG['OUT']}/ta_test_f{f}.npy") / 5
    np.save(f"{CFG['OUT']}/ta_oof.npy", oof.astype(np.float32)); np.save(f"{CFG['OUT']}/ta_test.npy", np.asarray(tst, np.float32))
    print("5-fold OOF AUC", round(roc_auc_score(y, oof), 5))
