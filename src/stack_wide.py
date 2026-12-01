"""Wide logistic stack: our 10 groups + public same-fold banks (goodpjw2008 OOF bank core 20, GPT-2 target-first, megayak GLM-boost x4).
Inputs: log-odds (probabilities are logit-transformed; log-odds/scores used as-is), standardized on the L2 train part.
Fair score = mean of per-fold AUC (L2 fit on 4 folds of OOF, scored on the 5th).  Usage: python src/stack_wide.py [C=...] [--ours-only|--public-only]"""
import sys, os, glob, warnings, numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.linear_model import LogisticRegression
sys.path.insert(0, "src"); from features import folds
warnings.filterwarnings("ignore")
C = float(next((a.split("=")[1] for a in sys.argv if a.startswith("C=")), 1.0))
PEN = "l1" if "--l1" in sys.argv else "l2"
mk = lambda: LogisticRegression(C=C, penalty=PEN, solver="liblinear" if PEN == "l1" else "lbfgs", max_iter=5000, tol=1e-8)
def z(v):
    v = v.astype(np.float64)
    if v.min() >= 0 and v.max() <= 1: v = np.log(np.clip(v, 1e-7, 1 - 1e-7) / (1 - np.clip(v, 1e-7, 1 - 1e-7)))
    return v
O, T = {}, {}
if "--public-only" not in sys.argv:
    def g(p): return sorted(x[len("oof/"):-len("_oof.npy")] for x in glob.glob(f"oof/{p}_oof.npy"))
    OURS = {"o_glmlgb": g("v2_glmlgb_l3_s*"), "o_glmlgb4": g("v2_glmlgb_l4_s0") + g("v2_glmlgb_l4_lr0.02_s0") + g("v2_glmlgb_l4_oi_s0"),
            "o_glm": g("v2_glm_s0"), "o_lgb4": g("v2_lgb_l4_s*"), "o_xgb2": g("v2_xgb_s*"),
            "o_lgbA": ["lgb_dte", "lgb_dte_s1", "lgb_dte_s2"], "o_xgbA": ["xgb_dte", "xgb_dte_s1", "xgb_dte_s2"],
            "o_catA": ["cat_dte", "cat_dte_s1", "cat_dte_s2"], "o_plrA": ["plr_s0", "plr_s1", "plr_s2"], "o_mlpA": ["mlp_dte_s0", "mlp_dte_s1", "mlp_dte_s2"]}
    if "--v3" in sys.argv:
        OURS.update({"o3_lgb": g("v3_lgb_gen_l3_s*"), "o3_lgb4": g("v3_lgb_gen_l4_s0"), "o3_xgb": g("v3_xgb_gen_s*"),
                     "o3_cat": g("v3_cat_gen_l3_s*"), "o3_glm": g("v3_glm_gen_s0"), "o3_glmohk": g("v3_glm_ohk_C0.02_s0")})
        OURS = {k: v for k, v in OURS.items() if v}
    for k, v in OURS.items():
        O[k] = z(np.mean([np.load(f"oof/{n}_oof.npy") for n in v], 0)); T[k] = z(np.mean([np.load(f"oof/{n}_test.npy") for n in v], 0))
if "--ours-only" not in sys.argv:
    man = pd.read_csv("ext/bank/manifest.csv")
    for n in (man.name if "--all" in sys.argv else man.name[man.core]):
        O[f"b_{n}"] = z(np.load(f"ext/bank/oof_{n}.npy")); T[f"b_{n}"] = z(np.load(f"ext/bank/test_{n}.npy"))
    O["gpt2"] = np.load("ext/gpt2/oof.npy").astype(np.float64); T["gpt2"] = np.load("ext/gpt2/test.npy").astype(np.float64)
    for n in ["glm_boost", "glm_boost_raw", "glm_boost_xgb", "glm_gen"]:
        O[f"m_{n}"] = z(np.load(f"ext/megayak/oof_{n}.npy")); T[f"m_{n}"] = z(np.load(f"ext/megayak/refit_{n}.npy"))
if "--plus" in sys.argv:  # round-2 banks: alex chilton (38), Sadam Torres (13), MathsOnChain (17)
    import json
    for k, m in json.loads(open("ext/alex/oof_manifest.json").read()).items():
        O[f"a_{k}"] = z(np.load(f"ext/alex/oof_{k}.npy")); T[f"a_{k}"] = z(np.load(f"ext/alex/test_{k}.npy"))
    for f in sorted(glob.glob("ext/sadam/pair_oof_*.csv")):
        n = f.split("pair_oof_")[1][:-4]
        O[f"s_{n}"] = z(pd.read_csv(f).is_fraud.values); T[f"s_{n}"] = z(pd.read_csv(f.replace("pair_oof_", "pair_test_")).is_fraud.values)
    for f in sorted(glob.glob("ext/moc/oof_*.npy")):
        n = f.split("oof_")[1][:-4]
        O[f"c_{n}"] = z(np.load(f)); T[f"c_{n}"] = z(np.load(f"ext/moc/test_{n}.npy"))
if "--q17" in sys.argv:  # Aman Atar Q17 bundle (16 public streams, same folds); members only, NOT the anchor file
    Zq = np.load("ext/q17/rank1_q17_streams.npz", allow_pickle=False)
    for n in [str(x) for x in Zq["stream_names"]]:
        O["q_" + n] = z(Zq["oof_" + n].astype(np.float64)); T["q_" + n] = z(Zq["test_" + n].astype(np.float64))
if "--gp" in sys.argv:  # our GenPure generative transformer (Kaggle GPU run), log-odds
    O["gp"] = np.load("oof/gp_oof.npy").astype(np.float64); T["gp"] = np.load("oof/gp_test.npy").astype(np.float64)
if "--gp2" in sys.argv:  # GenPure v2 (integer + cents tokens), log-odds
    O["gp2"] = np.load("oof/gp2_oof.npy").astype(np.float64); T["gp2"] = np.load("oof/gp2_test.npy").astype(np.float64)
if "--lc" in sys.argv:   # plain LGBM trained with confident-learning downweighting (src/label_clean.py w=cl thr=0.03 down=0.3)
    O["lc_cl"] = np.load("oof/lc_cl_0.03_0.3_oof.npy"); T["lc_cl"] = np.load("oof/lc_cl_0.03_0.3_test.npy")
if "--lcbase" in sys.argv:   # same LGBM without downweighting (control)
    O["lc_none"] = np.load("oof/lc_none_0.02_0.2_oof.npy"); T["lc_none"] = np.load("oof/lc_none_0.02_0.2_test.npy")
if "--gx" in sys.argv:  # dariushafshar GPU members (16 Nov): digit transformer, from-scratch target-first digit LM, CatBoost all-categorical; same folds
    for m in ("digit_transformer", "target_first_lm", "catboost_allcat"):
        O[f"gx_{m}"] = np.load(f"ext/gx/oof_gx_{m}.npy").astype(np.float64); T[f"gx_{m}"] = np.load(f"ext/gx/test_gx_{m}.npy").astype(np.float64)
if "--nb3" in sys.argv:  # notebook outputs 16 Nov: arizalfirdaus123 (cat_te, ebm_raw, mlp_te, realmlp_te, spline_glm) + zhenruiweng RealMLP 85 features
    for m in ["cat_te", "ebm_raw", "mlp_te", "realmlp_te", "spline_glm"]:
        O[f"ar_{m}"] = z(np.load(f"ext/nb3_ar/oof_{m}.npy")); T[f"ar_{m}"] = z(np.load(f"ext/nb3_ar/test_{m}.npy"))
    _o = pd.read_csv("ext/nb3_zw85/oof_predictions.csv"); O["zw85"] = z(_o.iloc[:, -1].values); T["zw85"] = z(pd.read_csv("ext/nb3_zw85/submission.csv").is_fraud.values)
if "--az" in sys.argv or "--azlm" in sys.argv:  # azizdzhon BPE-token bank (10-fold seed 42!): GBDTs, ResMLP, TabM, DistilGPT2 target-first LM
    for m in (["lm_dgpt2"] if "--azlm" in sys.argv else ["lgb", "xgb", "cat", "nn_resmlp", "nn_tabm", "lm_dgpt2"]):
        O[f"az_{m}"] = z(np.load(f"ext/az/{m}_f10.npy")); T[f"az_{m}"] = z(np.load(f"ext/az/{m}_f10_test.npy"))
if "--nb2" in sys.argv:  # banks downloaded 15 Nov night (Aman sovereign vault members, wguesdon trees, TabPack, Malyshev cross-fitted), src/new_banks2.py
    zb = np.load("ext/newbank2/bank.npz")
    for j, nm in enumerate(zb["names"]): O[f"n2_{nm}"] = z(zb["oof"][:, j]); T[f"n2_{nm}"] = z(zb["test"][:, j])
if "--yk" in sys.argv:  # yekenot (Vladimir Demidov) RealMLP PyTabKit v5 + PyTorch v28, fixed epochs, same folds (downloaded 15 Nov)
    for d in ("yk_tab", "yk_torch"):
        O[d] = z(pd.read_csv(f"ext/{d}/oof_preds.csv").is_fraud.values); T[d] = z(pd.read_csv(f"ext/{d}/submission.csv").is_fraud.values)
if "--dv" in sys.argv:  # daoviet GP + DVAE orthogonal member (ext/daoviet, downloaded 13 Nov)
    O["dv"] = z(np.load("ext/daoviet/oof_ours.npy").ravel()); T["dv"] = z(np.load("ext/daoviet/test_ours.npy").ravel())
if "--nb" in sys.argv:  # banks downloaded 15 Nov (golem b-g, subodh, sk20220623), filtered by src/new_banks.py
    zb = np.load("ext/newbank/bank.npz")
    for j, nm in enumerate(zb["names"]): O[f"n_{nm}"] = z(zb["oof"][:, j]); T[f"n_{nm}"] = z(zb["test"][:, j])
if "--g26" in sys.argv:  # goodpjw2008 GPT-2 seed 2026 with the 5-fold test file (v2, 15 Nov)
    O["g26"] = np.load("ext/g2026v2/gpt2_s2026_oof_5fold.npy").astype(np.float64); T["g26"] = np.load("ext/g2026v2/gpt2_s2026_test_5fold.npy").astype(np.float64)
if "--ta" in sys.argv:  # our GPT-2 target-anywhere generative classifier (Kaggle GPU run, replica start), log-odds
    O["ta"] = np.load("oof/ta_oof.npy").astype(np.float64); T["ta"] = np.load("oof/ta_test.npy").astype(np.float64)
if "--pair" in sys.argv:  # plain LGBM + exact float-pair TE keys (src/pair_te.py), raw score
    O["pair_te"] = np.load("oof/pair_lgb_te_oof.npy"); T["pair_te"] = np.load("oof/pair_lgb_te_test.npy")
if "--pairbase" in sys.argv:  # same LGBM without the pair keys (control arm)
    O["pair_base"] = np.load("oof/pair_lgb_base_oof.npy"); T["pair_base"] = np.load("oof/pair_lgb_base_test.npy")
if "--qc" in sys.argv:  # queyrusi shared digit CNN (3 seeds) + GEN GLM-boost bag, same folds; in-fold ranks -> logit by z()
    for nm, fn in [("qcnn", "predictions"), ("qgen", "gen_predictions")]:
        zq = np.load(f"ext/qcnn/{fn}.npz", allow_pickle=False); O[nm] = z(zq["oof"].astype(np.float64)); T[nm] = z(zq["test"].astype(np.float64))
if "--tl" in sys.argv:  # our GPT-2 target-last classifier (Kaggle GPU run), log-odds
    O["tl"] = np.load("oof/tl_oof.npy").astype(np.float64); T["tl"] = np.load("oof/tl_test.npy").astype(np.float64)
TICL = next((a.split("=")[1] for a in sys.argv if a.startswith("--tabicl=")), None)
if TICL:  # our own TabICL run (oof/<tag>_oof.npy / _test.npy), probabilities
    O["tabicl"] = z(np.load(f"oof/{TICL}_oof.npy")); T["tabicl"] = z(np.load(f"oof/{TICL}_test.npy"))
if "--lm7" in sys.argv:   # goodpjw2008 compact target-first LM, seed 7 (CC0), log-odds
    O["lm7"] = np.load("ext/lm7/lm7_oof_5fold.npy").astype(np.float64); T["lm7"] = np.load("ext/lm7/lm7_test_5fold.npy").astype(np.float64)
if "--g2026" in sys.argv: # goodpjw2008 target-first GPT-2 seed 2026 (CC0), log-odds; test = fold-0 model only for now
    O["g2026"] = np.load("ext/g2026/gpt2_s2026_oof_5fold.npy").astype(np.float64); T["g2026"] = np.load("ext/g2026/gpt2_s2026_test_f0.npy").astype(np.float64)
if "--maly" in sys.argv:  # Malyshev pool v9 (CC0): lazyyeou, Nilanjan, Malyshev members (good_* duplicates skipped)
    import json
    zb = np.load("ext/maly/pool_bank.npz"); mm = json.load(open("ext/maly/pool_manifest.json"))
    for j, nm in enumerate(mm["names"]):
        if nm.startswith("good_"): continue
        O[f"y_{nm}"] = z(zb["oof"][:, j]); T[f"y_{nm}"] = z(zb["test"][:, j])
if "--mlm" in sys.argv:  # megayak target-first GPT-2 (CC0), log-odds
    O["mlm"] = np.load("ext/mlm/lm_oof.npy").astype(np.float64); T["mlm"] = np.load("ext/mlm/lm_test.npy").astype(np.float64)
if "--qmap" in sys.argv:  # put each member's TEST values on its OOF distribution (rank -> OOF quantile); fixes members whose test file uses another scale
    from scipy.stats import rankdata
    for k in list(T):
        srt = np.sort(O[k]); q = (rankdata(T[k]) - 0.5) / len(T[k]); T[k] = np.interp(q * (len(srt) - 1), np.arange(len(srt)), srt)
if "--rank" in sys.argv:  # logit of normalized ranks: every member on one scale (AUC only sees order)
    from scipy.stats import rankdata
    rl = lambda v: np.log(((rankdata(v) - 0.5) / len(v)) / (1 - (rankdata(v) - 0.5) / len(v)))
    O = {k: rl(v) for k, v in O.items()}; T = {k: rl(v) for k, v in T.items()}
if "--nonn" in sys.argv:  # drop neural-net members (epoch picked on the scored fold can inflate their OOF)
    import json, re
    amap = json.loads(open("ext/alex/oof_manifest.json").read()) if os.path.exists("ext/alex/oof_manifest.json") else {}
    def is_nn(k):
        if k in ("o_mlpA", "o_plrA") or re.search(r"realmlp|tabm|gbn_|_mlp", k, re.I): return True
        if k.startswith("a_") and re.search(r"realmlp|tabm|mlp", amap.get(k[2:], {}).get("name", ""), re.I): return True
        return False
    drop = [k for k in list(O) if is_nn(k)]; print("dropping NN members:", drop)
    for k in drop: O.pop(k); T.pop(k)
O, T = pd.DataFrame(O), pd.DataFrame(T)
y = pd.read_csv("data/train.csv", usecols=["is_fraud"]).is_fraud.astype(int).values
if "--save" in sys.argv: O.astype(np.float32).to_parquet("cache/stack_O.parquet"); T.astype(np.float32).to_parquet("cache/stack_T.parquet")
fa, oof = [], np.zeros(len(y))
for a, b in folds(y):
    mu, sd = O.iloc[a].mean(), O.iloc[a].std()
    m = mk().fit((O.iloc[a] - mu) / sd, y[a])
    oof[b] = m.decision_function((O.iloc[b] - mu) / sd); fa.append(roc_auc_score(y[b], oof[b]))
mu, sd = O.mean(), O.std()
full = mk().fit((O - mu) / sd, y)
pt = full.predict_proba((T - mu) / sd)[:, 1]
w = pd.Series(full.coef_[0], index=O.columns).sort_values(ascending=False)
mode = ("ours" if "--ours-only" in sys.argv else "public" if "--public-only" in sys.argv else "wide") + ("_all" if "--all" in sys.argv else "") + ("_plus" if "--plus" in sys.argv else "") + ("_v3" if "--v3" in sys.argv else "") + ("_mlm" if "--mlm" in sys.argv else "") + ("_maly" if "--maly" in sys.argv else "") + ("_rank" if "--rank" in sys.argv else "") + ("_qmap" if "--qmap" in sys.argv else "") + ("_lm7" if "--lm7" in sys.argv else "") + ("_g2026" if "--g2026" in sys.argv else "") + ("_tabicl" if TICL else "") + ("_q17" if "--q17" in sys.argv else "") + ("_tl" if "--tl" in sys.argv else "") + ("_nonn" if "--nonn" in sys.argv else "") + ("_gp" if "--gp" in sys.argv else "") + ("_gp2" if "--gp2" in sys.argv else "") + ("_qc" if "--qc" in sys.argv else "") + ("_ta" if "--ta" in sys.argv else "") + ("_yk" if "--yk" in sys.argv else "") + ("_nb2" if "--nb2" in sys.argv else "") + ("_az" if "--az" in sys.argv else "") + ("_nb3" if "--nb3" in sys.argv else "") + ("_gx" if "--gx" in sys.argv else "") + ("_lc" if "--lc" in sys.argv else "") + ("_lcb" if "--lcbase" in sys.argv else "") + ("_azlm" if "--azlm" in sys.argv else "") + ("_dv" if "--dv" in sys.argv else "") + ("_nb" if "--nb" in sys.argv else "") + ("_g26" if "--g26" in sys.argv else "") + ("_pair" if "--pair" in sys.argv else "") + ("_pb" if "--pairbase" in sys.argv else "") + ("_l1" if PEN == "l1" else "")
print(f"[{mode} C={C}] {O.shape[1]} members  per-fold {np.round(fa,5).tolist()}  fold-mean {np.mean(fa):.5f}")
if "--show" in sys.argv: print(w.round(3).to_string())
tag = f"stack_{mode}_C{C}"
np.save(f"oof/{tag}_oof.npy", oof); np.save(f"oof/{tag}_test.npy", pt)
pd.DataFrame({"id": pd.read_csv("data/test.csv", usecols=["id"]).id, "is_fraud": pt}).to_csv(f"subs/{tag}.csv", index=False)
