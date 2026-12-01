"""29 Nov: everything clean in ONE stack at FIXED v68 weights: v32 + 21 nn29 + Davut lm/mlp + Samet strict(45). Mix at fixed weights."""
import numpy as np, pandas as pd
exec(open("src/add_nn29.py").read().split('print("clean:", ok, flush=True)')[0].replace("print(f\"{flag}", "0 and print(f\"{flag}"))
base_cols = list(O.columns)
for k in ok:
    o, t = M[k]; o = z(o); t = z(t); srt = np.sort(o); q = (rankdata(t) - 0.5) / len(t); O["nn_" + k] = o; T["nn_" + k] = np.interp(q * (len(srt) - 1), np.arange(len(srt)), srt)
ob = pd.read_csv("ext/davbank/oof_bank.csv").sort_values("id"); tb = pd.read_csv("ext/davbank/test_bank.csv").sort_values("id")
for k in ["lm_gpt2_seed2027", "realmlp"]:
    o = z(ob[k].values.astype(float)); t = z(tb[k].values.astype(float)); srt = np.sort(o); q = (rankdata(t) - 0.5) / len(t); O["dv_" + k] = o; T["dv_" + k] = np.interp(q * (len(srt) - 1), np.arange(len(srt)), srt)
strict = [k for k in pd.read_csv("cache/samet_ok.csv").iloc[:, 0] if "distill" not in k]
for k in strict:
    o = z(np.load(f"ext/samet/oof_{k}.npy").astype(float)); t = z(np.load(f"ext/samet/test_{k}.npy").astype(float)); srt = np.sort(o); q = (rankdata(t) - 0.5) / len(t)
    O["sm_" + k] = o; T["sm_" + k] = np.interp(q * (len(srt) - 1), np.arange(len(srt)), srt)
exec("tr = pd.read_csv(\"data/train.csv\")" + open("src/add_nn29.py").read().split("tr = pd.read_csv(\"data/train.csv\")")[1].split("if ok:")[0].replace("ref = mixcv(so)", "ref = mixcv(so)"))
for tag, cols_ in [("nn+dv", [c_ for c_ in O.columns if not c_.startswith("sm_")]), ("all", list(O.columns))]:
    oof = cv(O[cols_].values); same = mixcv(oof); np.save(f"oof/stack_combo_{tag.replace('+','')}_oof.npy", oof); mu_, sd_ = O[cols_].mean(), O[cols_].std(); np.save(f"oof/stack_combo_{tag.replace('+','')}_test.npy", LogisticRegression(C=0.03, max_iter=5000, tol=1e-8).fit((O[cols_] - mu_) / sd_, y).predict_proba((T[cols_] - mu_) / sd_)[:, 1])
    print(f"[{tag}] {len(cols_)} cols stack {fm(oof).mean():.6f} ({(fm(oof).mean()-fm(so).mean())*1e5:+.2f}) | mix fixed {(same.mean()-ref.mean())*1e5:+.2f}e-5 ({(same>ref).sum()}/5) {np.round((same-ref)*1e5,1)}", flush=True)
