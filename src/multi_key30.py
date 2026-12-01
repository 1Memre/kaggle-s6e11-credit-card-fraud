"""Greedy extra smoothing keys on top of v84a-style recipe (card_age|channel 0.1), robust rule: gain in stack-only, no-gcv AND full mix."""
import numpy as np
exec(open("src/ts_eval30.py").read().split("V = {")[0])
S1 = lgr(np.load("oof/stack_combo_all_oof.npy")); S84 = np.load("cache/ts/q0.7_C0.03.npy")
def K(*cs):
    k = raw[cs[0]].astype(str)
    for c in cs[1:]: k = k + "|" + raw[c].astype(str)
    return k.values
CAND = {"hour|channel": K("time_of_day_hour", "channel"), "hour|device": K("time_of_day_hour", "device_type"),
        "card_age|day": K("card_age_months", "day_of_week"), "hours|distance": K("hours_since_last_txn", "distance_from_home_km"),
        "hour|day": K("time_of_day_hour", "day_of_week"), "hour|card_type": K("time_of_day_hour", "card_type"),
        "card_age|device": K("card_age_months", "device_type"), "card_age|channel|hour": K("card_age_months", "channel", "time_of_day_hour"),
        "card_age|channel|device": K("card_age_months", "channel", "device_type"), "channel|device|hour": K("channel", "device_type", "time_of_day_hour"),
        "age|channel": K("customer_age", "channel"), "card_age|auth": K("card_age_months", "auth_method"), "hour|auth": K("time_of_day_hour", "auth_method")}
PRE = {"stack": rec(lgr(S84)), "nogcv": rec(.85 * lgr(.8 * lgr(S84) + .2 * C["sam2"]) + .15 * C["wall"]),
       "full": rec(.85 * lgr(.4 * lgr(S84) + .1 * C["sam2"] + .5 * C["gcv"]) + .15 * C["wall"])}
cur = {m: smooth(p, kv, .1) for m, p in PRE.items()}   # = v84a recipe
chosen = []
for rnd in range(4):
    base = {m: fm(zf(p)) for m, p in cur.items()}; best = None
    for name, key in CAND.items():
        if name in [c[0] for c in chosen]: continue
        for lam in [.05, .1, .2]:
            d = {m: fm(zf(smooth(cur[m], key, lam))) - base[m] for m in cur}
            ok = all(d[m].mean() > 0 and (d[m] > 0).sum() >= 4 for m in d)
            sc = min(d[m].mean() for m in d)
            print(f"r{rnd} {name} l{lam}: " + "  ".join(f"{m} {d[m].mean()*1e5:+.2f}({(d[m]>0).sum()}/5)" for m in d) + ("  OK" if ok else ""), flush=True)
            if ok and (best is None or sc > best[2]): best = (name, lam, sc)
    if best is None: print("no robust key left"); break
    chosen.append(best); print(">>> ADD", best, flush=True)
    cur = {m: smooth(p, CAND[best[0]], best[1]) for m, p in cur.items()}
print("CHOSEN", chosen)
