"""Builds the S6E11 write-up notebook (ipynb JSON) from markdown/code cells. Data (81 submissions) is embedded."""
import json, pathlib

HERE = pathlib.Path(__file__).parent
CSV = (HERE / "submissions.csv").read_text().strip()

cells = []
md = lambda s: cells.append(("markdown", s.strip("\n")))
code = lambda s: cells.append(("code", s.strip("\n")))

md(r"""
# S6E11 | 81 submissions: the public board ran the wrong way

**Final: private 0.94924, rank 385 / 3,769.** I kept a log of all 81 of my submissions, with their public and private scores. Across those 81 files, the public score is **negatively** rank-correlated with the private score: **Spearman −0.87**.

Almost every step that raised my public score lowered my private score. My best private file was an early, plain stack: **v6, private 0.94955, about rank 90**. Its public score (0.95263) was one of my lowest, so I never chose it.

This notebook shows the data and what I take from it. It needs no inputs; all scores are embedded below.

**Contents**
1. Public vs private: 81 submissions in one chart
2. Over time
3. Step by step: what moved public up and private down
4. Why my CV also missed it
5. What I would do differently
6. Method summary and credits
""")

code(r'''
import io
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import spearmanr

CSV = """''' + CSV + r'''"""
df = pd.read_csv(io.StringIO(CSV))

PURE = {"stack_lr", "v2", "v3_wide", "v4_wideplus", "v5_lm", "v6_fixed",
        "check_stack_full_leaky", "check_stack_clean"}
BOARD_A = {"alternative", "v9c_anchor", "v29e", "v30a", "v31c", "v33a", "v33c", "v35a", "v37a"}

def group(n):
    if n in PURE:
        return "1 plain stack (no post-processing, no public stacks mixed in)"
    if n in BOARD_A or (n.endswith("b") and n != "v22b"):
        return "3 board files (public-notebook submissions + my post-processing)"
    return "2 CV track (stack + public OOF stacks + post-processing)"

df["group"] = df["name"].map(group)
COL = {g: c for g, c in zip(sorted(df.group.unique()), ["#2b6cb0", "#38a169", "#dd6b20"])}
print(f"{len(df)} submissions, Spearman(public, private) = {spearmanr(df.public, df.private).correlation:+.3f}")
df.groupby("group")[["public", "private"]].agg(["count", "mean", "max"]).round(5)
''')

md(r"""
## 1. Public vs private

Each dot is one submission. If the public board were a good guide, the dots would rise to the right. They fall instead.
""")

code(r'''
fig, ax = plt.subplots(figsize=(10, 6.5))
for g, d in df.groupby("group"):
    ax.scatter(d.public, d.private, s=46, c=COL[g], label=g, alpha=.85, edgecolor="white", linewidth=.6)
for n in ["v6_fixed", "v7_mix", "v36a", "v76a", "v48b", "v78b", "v83b"]:
    r = df[df.name == n].iloc[0]
    ax.annotate(n, (r.public, r.private), textcoords="offset points", xytext=(6, 4), fontsize=9)
ax.axhline(0.94924, ls="--", c="grey", lw=1)
ax.text(df.public.min(), 0.94928, "my final private score (v76a)", fontsize=9, color="grey")
ax.set_xlabel("public AUC (~20% of test)"); ax.set_ylabel("private AUC (~80% of test)")
ax.set_title(f"81 submissions: Spearman(public, private) = {spearmanr(df.public, df.private).correlation:+.2f}")
ax.legend(loc="lower left", fontsize=9, frameon=False); ax.grid(alpha=.25)
plt.tight_layout(); plt.show()
''')

md(r"""
## 2. Over time

Submissions in the order I made them. My public score climbed steadily, from 0.951 to 0.958. Over the same period, my private score fell from 0.9495 to as low as 0.9449.
""")

code(r'''
fig, ax1 = plt.subplots(figsize=(11, 5))
ax2 = ax1.twinx()
for g, d in df.groupby("group"):
    ax1.scatter(d.order, d.public, marker="^", s=30, c=COL[g], alpha=.8)
    ax2.scatter(d.order, d.private, marker="o", s=30, c=COL[g], alpha=.8, label=g)
ax1.plot(df.order, df.public.cummax(), c="black", lw=1, ls=":", label="best public so far")
ax1.set_xlabel("submission #"); ax1.set_ylabel("public AUC  (triangles)"); ax2.set_ylabel("private AUC  (circles)")
ax1.set_title("Public kept rising; private peaked at submission #6")
h1, l1 = ax1.get_legend_handles_labels(); h2, l2 = ax2.get_legend_handles_labels()
ax2.legend(h1 + h2, l1 + l2, loc="upper center", bbox_to_anchor=(.5, -.13), ncol=2, fontsize=8, frameon=False); ax1.grid(alpha=.25)
plt.tight_layout(); plt.show()
''')

md(r"""
## 3. Step by step: each change, public delta vs private delta

Each pair differs by one main change, so each row roughly isolates one idea. Deltas are in units of 1e-5 AUC. Public has about 1/4 of the private rows, so its noise is about twice as large (roughly ±4 vs ±2).
""")

code(r'''
pairs = [
    ("v6_fixed", "v7_mix",   "mix in a public notebook's stack (goodpjw, 50/50)"),
    ("v6_fixed", "v8",       "mix in two public notebooks' stacks"),
    ("check_stack_clean", "check_stack_full_leaky", "keep 9 members with leaky OOF"),
    ("check_stack_clean", "check_stack_clean_smooth", "same-fold neighbour smoothing"),
    ("v17a", "v23a",         "same-fold neighbour smoothing"),
    ("v18a", "v21a",         "smoothing on hours_since_last_txn"),
    ("v32c", "v36a",         "park 'zero-fraud zones' at the bottom"),
    ("v78b", "v83b",         "park more zero-fraud cells (board file)"),
    ("v68a", "v69a",         "add a low-weight stack of public OOF members"),
    ("v78b", "v86b",         "blend 10% of my CV file into the board file"),
    ("v76a", "v78b",         "CV file -> best board file"),
]
rows = []
for a, b, what in pairs:
    A, B = df.set_index("name").loc[a], df.set_index("name").loc[b]
    rows.append((f"{a} -> {b}", what, round((B.public - A.public) * 1e5), round((B.private - A.private) * 1e5)))
t = pd.DataFrame(rows, columns=["step", "change", "public Δ (1e-5)", "private Δ (1e-5)"])
t["same sign?"] = np.where(np.sign(t.iloc[:, 2]) == np.sign(t.iloc[:, 3]), "yes", "NO")
t
''')

code(r'''
fig, ax = plt.subplots(figsize=(10, 6))
y = np.arange(len(t))[::-1]
ax.barh(y + .18, t["public Δ (1e-5)"], height=.36, color="#a0aec0", label="public Δ")
ax.barh(y - .18, t["private Δ (1e-5)"], height=.36, color="#c53030", label="private Δ")
ax.set_yticks(y); ax.set_yticklabels([f"{s}\n{c}" for s, c in zip(t.step, t.change)], fontsize=8)
ax.axvline(0, c="black", lw=.8); ax.set_xscale("symlog", linthresh=50)
ax.set_xlabel("change in AUC (1e-5, symlog scale)")
ax.set_title("Each step: grey = public, red = private. They point opposite ways in 10 of 11.")
ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(.5, -.1), ncol=2); ax.grid(axis="x", alpha=.25)
plt.tight_layout(); plt.show()
''')

md(r"""
**What the table says: 10 of the 11 steps moved the two boards in opposite directions.**

* **Mixing in other people's stacks was the most costly step.** v6 → v7 gained +44 on public and lost −37 on private. My best explanation is in section 4: their OOF files look better on my folds than the models really are.
* **Members with leaky OOF were a public-only gain.** They added +30 on public, and I took that as proof the gain was real. On private they added nothing (−1).
* **Neighbour smoothing went the wrong way three times out of three.** Each time it gained about +16 to +19 on public and lost −8 to −15 on private. The method: pull each row's prediction toward the mean of rows in the same fold with the same value of `hours_since_last_txn`, the integer part of the balance, or `distance_from_home_km`.
* **Zero-fraud zones were neutral on private.** Parking extra "zero-fraud cells" on top of them lost on both boards. My nested CV had already flagged this step (−221).
* **Adding a small-weight stack of Samet Coşkun's public OOF members (v68a → v69a) lost on public but gained on private.** I rejected it because of the public score.
* **The board files were the clearest case.** They gained about +400 on public and lost about −335 on private.
* **Blending 10% of my CV file into the board file** lost −17 on public but gained +56 on private.
""")

md(r"""
## 4. Why my CV also missed it

I relied on CV: the same 5 folds as the public OOF banks, and later nested selection and a check that a change helps on at least 4 of the 5 folds. Even so, several steps passed CV and still lost on private:

| step | CV Δ (1e-5) | private Δ (1e-5) |
|---|---|---|
| v6 → v8 (add public notebook stacks) | **+22** | **−40** |
| smoothing (v18a → v22a) | +15 | −13 |

My best explanation is that **some public OOF files are optimistic**. A notebook's OOF can carry choices that were tuned on the full training set, or on the public board: which members to keep, which weights, which post-processing. The OOF then scores better on my folds than the model really is. When I stack on top of it, my CV rewards whatever matches that file most closely.

Late in the competition I added a stricter rule: a change has to help in three settings at once (the stack on its own, the mix without the strongest public OOF, and the full mix). But I built that rule to explain files that had **lost on public**, such as v69a and v70a. On private, those two turned out to be my best late files (0.94930 and 0.94931). So even my safeguard was partly tuned to the public board.
""")

code(r'''
best = df.sort_values("private", ascending=False).head(8)[["order", "name", "group", "public", "private"]]
print("Top private submissions:")
best
''')

md(r"""
### What following the public board cost me

At each point in time, suppose I had picked the submission with the best public score so far. The black line shows that file's private score. The blue line is the best private score among my submissions up to that point. The gap between the two lines is what trusting the public board cost.
""")

code(r'''
pick_pub = df.loc[[df.public[:i + 1].idxmax() for i in range(len(df))], "private"].values
fig, ax = plt.subplots(figsize=(11, 4.5))
ax.plot(df.order, df.private.cummax(), c="#2b6cb0", lw=2, label="best private so far (hindsight)")
ax.plot(df.order, pick_pub, c="black", lw=2, label="private of the best-public file so far")
ax.fill_between(df.order, pick_pub, df.private.cummax(), color="#c53030", alpha=.15, label="cost of following public")
ax.axhline(0.94924, ls="--", c="grey", lw=1); ax.text(81, 0.94915, "my actual final (v76a)", fontsize=9, color="grey", ha="right", va="top")
ax.set_xlabel("submission #"); ax.set_ylabel("private AUC")
ax.set_title(f"Following public would have ended at {pick_pub[-1]:.5f}; the best file was {df.private.max():.5f}")
ax.legend(frameon=False, loc="lower left", fontsize=9); ax.grid(alpha=.25)
plt.tight_layout(); plt.show()
''')

md(r"""
## 5. What I would do differently

1. **Keep one plain stack in my final pair**: only my own models, or members whose OOF I have checked, with no post-processing. Mine (v6) would have finished about 90th instead of 385th.
2. **Treat public OOF stacks as features to test, not as building blocks.** Before using one, check its OOF and test predictions against each other, as in the next point.
3. **Check every change for drift**: compare how much it moves the test ranking with how much it moves the OOF ranking. If a change moves test much more than OOF, or much less, the CV gain probably won't hold up on the hidden data.
4. **Don't count a public gain as evidence.** Here a +40 public gain usually came with a private loss. On this data, a step that gained on public was more likely to lose on private than not.

The good news: picking one CV-track file for my final pair saved about 0.0034 AUC. My board file scored 0.94589 on private.
""")

md(r"""
## 6. Method summary

* **Members.** 301 sets of logit OOF and test predictions, all on the shared `StratifiedKFold(5, shuffle=True, random_state=42)` folds:
  * my own models: GBDTs and small target-first LMs
  * public OOF banks (GLM-boost, RealMLP, LMs and others); I re-scored each one on my folds and dropped any with leaks
* **Stacker.** L2 logistic regression (C = 0.03), then a weighted logit mix with a few public OOF stacks.
* **Post-processing.** Same-fold neighbour smoothing and zero-fraud zones. As shown above, these helped public but not private.
* **Selection.** Nested CV (choose on 4 folds, score on the 5th), bootstrap within folds, and a simulated 20% public split.
* **Final pair.** v76a (CV track) + v78b (board file). v76a counted: 0.94924.

**Credits.** Thank you to everyone who shared OOF and test predictions. The ones I used include goodpjw2008 (Wide LM stack, board-model steps), sameershaikh27 (GLM-boost), megayak (target-first LM, RealMLP), Samet Coşkun (OOF members), daoviet, amanatar, monya1, busyaprime, kirderf, alexchilton, Anelie and xiffly, and the authors of the public board files I built on (areebbb, mzishran, dennis6886). The target-first LM idea is Chris Deotte's, from S6E10.

If you have a similar log of public and private scores from this competition, I would like to know whether your public board ran the same way.
""")

nb = {"cells": [], "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                                "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}
for i, (kind, src) in enumerate(cells):
    c = {"cell_type": kind, "id": f"c{i:02d}", "metadata": {}, "source": src}
    if kind == "code":
        c.update(execution_count=None, outputs=[])
    nb["cells"].append(c)
out = HERE / "s6e11-81-submissions-public-vs-private.ipynb"
out.write_text(json.dumps(nb, indent=1, ensure_ascii=False))
(HERE / "_check.py").write_text("import matplotlib; matplotlib.use('Agg')\n" + "\n\n".join(
    s.replace("plt.show()", "plt.savefig(f'_fig{__import__(\"random\").randint(0,9999)}.png')") for k, s in cells if k == "code"))
print("wrote", out)
