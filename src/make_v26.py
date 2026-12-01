"""v26a: diversify v18a with two more independent stacks (dhananjayk2609 'dk' nested 0.95260, Aman 'sov' 0.952572) at small weights,
then the v22 smoothing (hours exact 0.1, balance int 0.1) on test. Reports CV of the mix (before smoothing) and test-side diversity."""
import sys, numpy as np, pandas as pd
from scipy.stats import rankdata, spearmanr
from sklearn.metrics import roc_auc_score
sys.path.insert(0, "src"); from features import folds
y = pd.read_csv("data/train.csv", usecols=["is_fraud"]).is_fraud.astype(int).values; F = folds(y); ids = pd.read_csv("data/test.csv", usecols=["id"]).id.values
lg = lambda r: np.log(r / (1 - r)); L = lambda v: lg((rankdata(v) - 0.5) / len(v)); fm = lambda s: np.array([roc_auc_score(y[b], s[b]) for _, b in F])
P = lambda o, t: (L(np.asarray(o).ravel()), L(np.asarray(t).ravel()))
S0 = P(np.load("oof/stack_wide_plus_v3_mlm_qmap_q17_gp_gp2_qc_yk_nb_g26_C0.03_oof.npy"), np.load("oof/stack_wide_plus_v3_mlm_qmap_q17_gp_gp2_qc_yk_nb_g26_C0.03_test.npy"))
sam2 = P(pd.read_csv("ext/sameer2/oof.csv").nested_winner.values, pd.read_csv("ext/sameer2/submission.csv").is_fraud.values)
g12 = P(np.load("ext/gstack/wide_lm_stack_nested.npy"), np.load("ext/gstack/wide_lm_stack_test.npy"))
gcv = P(np.load("oof/gcv_replay_oof.npy"), pd.read_csv("ext/gcv/submission_cv.csv").is_fraud.values)
dk = P(np.load("ext/dk/stack_oof.npy"), np.load("ext/dk/stack_test.npy")); sov = P(np.load("ext/sov/oof_sovereign_dediluted_0952572.npy"), np.load("ext/sov/test_sovereign_dediluted_0952572.npy"))
mix = lambda parts: tuple(sum(w * p[i] for p, w in parts) for i in (0, 1))
v18 = mix([(S0, .125), (sam2, .125), (g12, .25), (gcv, .5)]); b = fm(v18[0])
v26 = mix([(v18, .7), (dk, .15), (sov, .15)]); f = fm(v26[0])
print(f"v18a {b.mean():.5f} | v26 mix {f.mean():.5f} better {sum(f > b)}/5")
print("test rank corr: dk vs v18", round(spearmanr(dk[1], v18[1]).correlation, 5), "| sov vs v18", round(spearmanr(sov[1], v18[1]).correlation, 5),
      "| OOF: dk vs v18", round(spearmanr(dk[0], v18[0]).correlation, 5), "sov vs v18", round(spearmanr(sov[0], v18[0]).correlation, 5))
te = pd.read_csv("data/test.csv", dtype=str)
def sm(s, key, lam, k=1):
    g = pd.factorize(key)[0]; cnt = np.bincount(g); sw = np.bincount(g, weights=s)
    me = np.where(cnt[g] > 1, (sw[g] - s) / np.maximum(cnt[g] - 1, 1), s); return s + lam * (cnt[g] - 1) / (cnt[g] - 1 + k) * (me - s)
t = sm(sm(L(v26[1]), te["hours_since_last_txn"], 0.1), te["account_balance_usd"].str.split(".").str[0], 0.1)
pd.DataFrame({"id": ids, "is_fraud": 1 / (1 + np.exp(-t))}).to_csv("subs/v26a.csv", index=False)
print("rank corr v26a vs v22a", round(spearmanr(t, L(pd.read_csv("subs/v22a.csv").is_fraud.values)).correlation, 6))
