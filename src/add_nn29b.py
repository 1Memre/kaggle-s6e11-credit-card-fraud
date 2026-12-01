"""29 Nov: muhakabartay 6 + hongbotrn 3 members: checks (AUC, leak jump, drift), add clean ones to the 'all' combo stack (301 cols),
then v76a recipe OOF with the new stack vs v76a (bootstrap) + test file v77a."""
import numpy as np, pandas as pd
exec(open("src/combo_all.py").read().split('exec("tr = pd.read_csv')[0])
newM = {}
for k in ["glm_art", "glm_boost", "glm_keys", "glm_tok", "lgb_l4", "realmlp_emb"]:
    newM["mk_" + k] = (np.load(f"ext/nn29b/muhakabartay/runs__{k}__oof.npy").astype(float), np.load(f"ext/nn29b/muhakabartay/runs__{k}__test.npy").astype(float))
for k in ["NN_RAW", "NN_TE", "BAND_CB"]:
    o = pd.read_parquet(f"ext/nn29b/hongbotrn/s6e11_stage2_outputs__oof_{k}.parquet").sort_values("id"); t = pd.read_parquet(f"ext/nn29b/hongbotrn/s6e11_stage2_outputs__test_predictions_{k}.parquet").sort_values("id")
    newM["hb_" + k] = (o.iloc[:, 1].values.astype(float), t.iloc[:, 1].values.astype(float))
ok2 = []
for k, (o, t) in newM.items():
    w = lgr(o); sm_ = np.bincount(g, weights=w); gm = np.where(c[g] > 1, (sm_[g] - w) / np.maximum(c[g] - 1, 1), w)
    l0 = fm(cv(np.column_stack([O["gpt2"].values, w]))).mean(); l1 = fm(cv(np.column_stack([O["gpt2"].values, w, gm]))).mean(); j = (l1 - l0) * 1e5
    dr = (1 - spearmanr(t, st).correlation) / (1 - spearmanr(o, so).correlation); a = roc_auc_score(y, w)
    flag = j < 2.0 and dr < 1.3 and a > 0.94; ok2 += [k] if flag else []
    print(f"{'OK' if flag else '--'} {k:16s} OOF {a:.5f} folds {np.round(fm(w),4)} jump {j:+.1f} drift {dr:.2f}", flush=True)
for k in ok2:
    o, t = newM[k]; o = z(o); t = z(t); srt = np.sort(o); q = (rankdata(t) - 0.5) / len(t); O["x_" + k] = o; T["x_" + k] = np.interp(q * (len(srt) - 1), np.arange(len(srt)), srt)
cols_ = list(O.columns); oof = cv(O[cols_].values); print(f"new stack {len(cols_)} cols CV {fm(oof).mean():.6f} (all-combo was 0.952785)", flush=True)
mu_, sd_ = O[cols_].mean(), O[cols_].std(); pt = LogisticRegression(C=0.03, max_iter=5000, tol=1e-8).fit((O[cols_] - mu_) / sd_, y).predict_proba((T[cols_] - mu_) / sd_)[:, 1]
np.save("oof/stack_combo_all2_oof.npy", oof); np.save("oof/stack_combo_all2_test.npy", pt)
