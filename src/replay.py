"""CV idea: REPLAY board files onto our OOF. Fit ridge: L(board test ranks) ~ our members' TEST logits (no labels used),
then apply the same weights to the members' OOF -> CV of the board file's direction. If a board file replays above our stack/mix,
its direction is CV-real and a replay-weighted file is a CV-supported candidate."""
import sys, numpy as np, pandas as pd
from scipy.stats import rankdata
from sklearn.linear_model import Ridge
src = open("src/make_v32.py").read().split("oof = np.zeros(n)")[0]; exec(src)
lg = lambda r: np.log(r / (1 - r)); L = lambda v: lg((rankdata(v) - 0.5) / len(v))
te = pd.read_csv("data/test.csv", usecols=["id"]); ids = te.id.values
load = lambda p: pd.read_csv(p).set_index("id").loc[ids].is_fraud.values
mu, sd = O.mean(), O.std(); Os = ((O - mu) / sd).values; Ts = ((T - mu) / sd).values
print("members", Os.shape[1], flush=True)
s32 = np.load("oof/stack_v32_oof.npy"); print(f"our stack v32 OOF CV {fm(s32).mean():.6f}", flush=True)
targets = {"v36a(ours)": "subs/v36a.csv", "step_Q": "ext/gboard/submission_step_q.csv", "step_X": "ext/gboard/submission_step_x.csv",
           "step_Z": "ext/gboard/submission_step_z.csv", "areeb_95567": "ext/areeb/submission_95567.csv", "v44b": "subs/v44b.csv"}
for nm, p in targets.items():
    t = L(load(p))
    for a in (1.0, 100.0):
        m = Ridge(alpha=a).fit(Ts, t); r2 = m.score(Ts, t); rep = Os @ m.coef_
        f = fm(rep); print(f"{nm:12s} alpha {a:5.0f}  test R2 {r2:.4f}  replay OOF CV {f.mean():.6f}  vs stack {(f.mean()-fm(s32).mean())*1e5:+.1f}e-5 ({(f>fm(s32)).sum()}/5)", flush=True)
