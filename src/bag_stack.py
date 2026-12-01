"""29 Nov: feature-bagged combo stack: 6 LR stacks on random 70% member subsets, averaged (logit). Compare stack CV and v76 recipe."""
import numpy as np, pandas as pd
exec(open("src/combo_all.py").read().split('exec("tr = pd.read_csv')[0])
cols = list(O.columns); rng = np.random.RandomState(7); acc = np.zeros(n)
base = fm(np.load("oof/stack_combo_all_oof.npy")); print("all-stack", base.mean().round(6), flush=True)
for b_ in range(6):
    sub = list(rng.choice(cols, int(.7 * len(cols)), replace=False)); o = cv(O[sub].values); acc += o
    print(f"bag {b_}: {fm(o).mean():.6f} | avg so far {fm(acc).mean():.6f} ({(fm(acc).mean()-base.mean())*1e5:+.2f}, {(fm(acc)>base).sum()}/5)", flush=True)
np.save("oof/stack_combo_bag_oof.npy", acc / 6)
