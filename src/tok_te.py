"""Idea: the data was most likely written by a GPT-2 generator (GReaT), token by token. Our digit keys cut numbers at fixed
digit positions, but GPT-2 cuts them at its own token boundaries (' 1269.35' -> ' 12' '69' '.' '35'; ' 3233.0' -> ' 3' '233' '.' '0').
New keys per float column (built from the value exactly as written in the CSV):
  tk1   = first token (+ number of integer tokens)    tk12 = first two tokens    tkint = all integer-part tokens joined
A/B on the same harness as orig_aug.py: plain LightGBM (4 leaves) on raw columns + out-of-fold TE of the te3 keys,
with and without the extra token keys. Usage: python src/tok_te.py [folds=0,1,2,3,4] [lr=0.1] [--save]"""
import sys, time, numpy as np, pandas as pd, lightgbm as lgb
from tokenizers import Tokenizer
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.metrics import roc_auc_score
sys.path.insert(0, "src"); from features import *; from te2 import enc, FLOATS; from te3 import build_keys3
opt = dict(a.split("=") for a in sys.argv[1:] if "=" in a)
FOLDS = [int(x) for x in opt.get("folds", "0,1,2,3,4").split(",")]; LR = float(opt.get("lr", 0.1))
tr, te, y, _ = load(); n, nt = len(tr), len(te)
cols = [c for c in tr.columns if c != "id"]
full = pd.concat([tr[cols], te[cols]], ignore_index=True)
raw = pd.concat([pd.read_csv("data/train.csv", dtype=str, usecols=list(FLOATS)), pd.read_csv("data/test.csv", dtype=str, usecols=list(FLOATS))], ignore_index=True)
tok = Tokenizer.from_file("ext/qcnn/gpt2-tokenizer.json")
K = build_keys3(full); base_names = list(K)
for c in FLOATS:
    u = raw[c].unique(); m1, m12, mi = {}, {}, {}
    for s in u:
        t = tok.encode(" " + s).tokens; ip = t[:t.index(".")] if "." in t else t
        m1[s] = f"{len(ip)}|{ip[0]}"; m12[s] = "|".join(t[:2]); mi[s] = "|".join(ip)
    for nm, mp in [("tk1", m1), ("tk12", m12), ("tkint", mi)]:
        K[f"{nm}_{c}"] = pd.factorize(raw[c].map(mp))[0].astype(np.int64)
tok_names = [k for k in K if k.startswith("tk")]
# how many token keys are genuinely new (not a relabeling of an existing digit key)?
for k in tok_names:
    c = k.split("_", 1)[1]
    same = [b for b in base_names if c in b and pd.crosstab(K[k], K[b]).astype(bool).sum(1).max() == 1 and pd.crosstab(K[b], K[k]).astype(bool).sum(1).max() == 1]
    print(f"{k:28s} {len(np.unique(K[k])):6d} values; identical to: {same if same else '-'}", flush=True)
RAW = full[NUMS + BOOLS].astype(float).copy()
for c in CAT_STR: RAW[c] = pd.Categorical(full[c]).codes

def te_mat(names, fit_idx, fit_y, rows_idx, inner, prior, smooth=100):
    M = np.zeros((len(rows_idx), len(names)), np.float32)
    for j, nm in enumerate(names):
        k = K[nm]
        if inner is None: M[:, j] = enc(k[fit_idx], fit_y, k[rows_idx], prior, smooth)
        else:
            for keep, out in inner: M[out, j] = enc(k[fit_idx[keep]], fit_y[keep], k[fit_idx[out]], prior, smooth)
    return M

def run(f, names):
    a, b = folds(y)[f]; t0 = time.time(); prior = y[a].mean()
    inner = list(StratifiedKFold(5, shuffle=True, random_state=SEED + 10 + f).split(np.zeros(len(a)), y[a]))
    XA = np.hstack([RAW.values[a], te_mat(names, a, y[a], a, inner, prior)])
    XB = np.hstack([RAW.values[b], te_mat(names, a, y[a], b, None, prior)])
    XT = np.hstack([RAW.values[n:], te_mat(names, a, y[a], np.arange(n, n + nt), None, prior)]) if "--save" in sys.argv else None
    i_tr, i_es = train_test_split(np.arange(len(a)), test_size=0.1, stratify=y[a], random_state=f)
    m = lgb.LGBMClassifier(objective="binary", learning_rate=LR, num_leaves=4, min_child_samples=100, subsample=0.8, subsample_freq=1,
                           colsample_bytree=0.5, reg_lambda=1.0, n_estimators=20000, verbose=-1, n_jobs=4, random_state=0)
    m.fit(XA[i_tr], y[a][i_tr], eval_set=[(XA[i_es], y[a][i_es])], eval_metric="auc", callbacks=[lgb.early_stopping(200, verbose=False)])
    pb = m.predict(XB, raw_score=True); auc = roc_auc_score(y[b], pb)
    print(f"fold {f} {len(names):3d} keys AUC {auc:.5f} iters {m.best_iteration_} ({time.time()-t0:.0f}s)", flush=True)
    return auc, pb, (m.predict(XT, raw_score=True) if XT is not None else None)

res = {}
for arm, names in [("base", base_names), ("+tokens", base_names + tok_names)]:
    out = [run(f, names) for f in FOLDS]; res[arm] = [o[0] for o in out]
    if "--save" in sys.argv and len(FOLDS) == 5:
        oof = np.zeros(n); pt = np.zeros(nt)
        for f, o in zip(FOLDS, out): oof[folds(y)[f][1]] = o[1]; pt += o[2] / 5
        tag = "tok_lgb_" + ("base" if arm == "base" else "tok"); np.save(f"oof/{tag}_oof.npy", oof); np.save(f"oof/{tag}_test.npy", pt)
for arm, v in res.items(): print(f"{arm:8s} mean {np.mean(v):.5f}  vs base {np.mean(v) - np.mean(res['base']):+.5f}  per-fold {np.round(v, 5).tolist()}")
