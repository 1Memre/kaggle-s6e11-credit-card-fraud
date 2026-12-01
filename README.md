# Kaggle Playground S6E11: Predicting Credit Card Fraud

My code and working log for [Playground Series S6E11](https://www.kaggle.com/competitions/playground-series-s6e11) (metric: ROC AUC).

**Final result: private 0.94924, rank 385 / 3,769.**

The write-up notebook, with charts, is on Kaggle:
[S6E11 | 81 submissions: public vs private](https://www.kaggle.com/code/emreobanmm/s6e11-81-submissions-public-vs-private)

## The main lesson

Across my 81 submissions, the public score was **negatively** rank-correlated with the private score (Spearman −0.87).

- My best private file was an early, plain stack: v6, private 0.94955, about rank 90. Its public score was one of my lowest, so I did not pick it.
- In 10 of 11 one-change steps, public and private moved in opposite directions. These steps were mixing in public notebooks' stacks, neighbour smoothing, and building on public "board" files.
- I submitted two finals: a CV-track file and a public-board file. The CV-track file (v76a) is the one that counted. The board file (v78b) had public 0.95809 but private 0.94589.

The scores of all 81 submissions are in [`kaggle_notebook/writeup/submissions.csv`](kaggle_notebook/writeup/submissions.csv).

## Approach

- **Folds.** `StratifiedKFold(5, shuffle=True, random_state=42)`, the same folds most public OOF banks use. The code is in `src/features.py`.
- **Members.** 301 sets of logit OOF and test predictions:
  - my own GBDTs and small target-first language models (`kaggle_notebook/`)
  - public OOF banks, each re-scored on my folds and checked for leaks (`src/add_*.py`, `src/leak_check.py`)
- **Stacker.** L2 logistic regression, C = 0.03 (`src/stack_wide.py`). Then a weighted logit mix with a few public OOF stacks.
- **Post-processing.** Same-fold neighbour smoothing (`src/nbr_smooth*.py`) and zero-fraud zones (`src/zone_*.py`). Both raised the public score but did not help on private.
- **Selection.** Nested CV (choose on 4 folds, evaluate on the 5th), bootstrap within folds, and a simulated 20% public split (`src/pick_sim.py`, `src/private_sim.py`).
- **Submission files.** Each `src/make_vNN.py` builds submission `vNN`. Files ending in `a` are the CV track; files ending in `b` are the public-board track.

## Repository layout

| Path | Contents |
|---|---|
| `src/` | All experiment, stacking and submission scripts (about 225 files) |
| `kaggle_notebook/` | Kaggle notebooks for my own LM / GenPure members |
| `kaggle_notebook/writeup/` | The write-up notebook, its builder script and the submission scores |
| `RESUME.md` | Day-by-day working log (in Turkish): every experiment, result and decision |

## Not included

The competition data, the downloaded public OOF banks, my own OOF and test predictions, and the submission files are not in this repository. They are large, and many of the public banks belong to other authors. So the scripts will not run as-is. They read from `data/`, `ext/`, `oof/` and `cache/`.

## Credits

Many members of my stack came from public OOF and test predictions that other competitors shared. Thank you to all of them. The ones I used include:

- goodpjw2008, sameershaikh27, megayak, Samet Coşkun, daoviet, amanatar, monya1, busyaprime, kirderf, alexchilton, Anelie and xiffly
- the authors of the public board files I built on: areebbb, mzishran, dennis6886

The target-first LM idea is Chris Deotte's, from S6E10.
