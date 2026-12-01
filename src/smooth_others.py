"""Apply the v22 smoothing (hours exact 0.1, balance int 0.1; honest same-fold neighbours in CV) to other final candidates."""
import numpy as np, pandas as pd
src = open("src/nbr_smooth3.py").read(); exec(src.split("st0 = smooth(")[0])
sm22 = lambda x: smooth(smooth(x, raw["hours_since_last_txn"].values, 0.1), raw["account_balance_usd"].str.split(".").str[0].values, 0.1)
S17 = St("stack_wide_plus_v3_mlm_qmap_q17_gp_gp2_qc_yk_nb_g26_C0.03")
cands = {"v17a": .25 * S17[0] + .25 * sam2[0] + .5 * g12[0], "v18a": s[:n], "our stack alone": S17[0]}
for k, v in cands.items():
    b, a = fm(v), fm(sm22(v)); print(f"{k:16s} {b.mean():.5f} -> smoothed {a.mean():.5f}  better {sum(a > b)}/5")
