"""Neighbour smoothing with GPT-2 BPE token groups (how the generator wrote each number), on top of v22 (hours + balance:int).
Keys per float column: first token, last integer token, all integer tokens, number of integer tokens + first token, decimal token."""
import numpy as np, pandas as pd
from tokenizers import Tokenizer
src = open("src/nbr_smooth3.py").read(); exec(src.split("st0 = smooth(")[0])
st = smooth(smooth(s[:n], raw["hours_since_last_txn"].values, 0.1), raw["account_balance_usd"].str.split(".").str[0].values, 0.1)
cur = fm(st); print("v22 (CV)", cur.mean().round(5), flush=True)
tok = Tokenizer.from_file("ext/qcnn/gpt2-tokenizer.json")
FL = ["amount_usd", "hours_since_last_txn", "distance_from_home_km", "account_balance_usd", "velocity_score", "merchant_risk_score"]
K = {}
for c in FL:
    u = raw[c].unique(); mp = {}
    for v in u:
        t = tok.encode(" " + v).tokens; ip = t[:t.index(".")] if "." in t else t; dp = t[t.index(".") + 1:] if "." in t else []
        mp[v] = (ip[0], ip[-1], "|".join(ip), f"{len(ip)}|{ip[0]}", "|".join(dp))
    M = raw[c].map(mp)
    for j, nm in enumerate(["first", "lastint", "int", "len+first", "dec"]): K[f"{c}:{nm}"] = M.str[j].values
res = []
for kn, kv in K.items():
    m, b5, p = nested(lambda l: smooth(st, kv, l), cur); res.append((m, kn, b5, p))
for m, kn, b5, p in sorted(res, reverse=True)[:10]: print(f"{kn:36s} nested {m:.5f} (v22 {cur.mean():.5f}) better {b5}/5 picks {p}")
