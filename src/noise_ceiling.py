"""Noise-ceiling test (S6E9 idea): calibrate the final OOF score to probabilities (cross-fitted isotonic), then resample labels
y* ~ Bernoulli(p) many times and compute AUC(p, y*). If the observed AUC(s, y) is close to the simulated mean, the model behaves as if
its probabilities were the truth: there is no visible headroom left (necessary, not sufficient, for being at the Bayes limit)."""
import sys, numpy as np, pandas as pd
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import roc_auc_score
src = open("src/nbr_smooth.py").read(); exec(src.split("base = fm(s[:n])")[0])     # s = [v18 OOF ; test], y, F, n
so = s[:n]; p = np.zeros(n)
for a, b in F: p[b] = IsotonicRegression(out_of_bounds="clip", y_min=1e-6, y_max=1 - 1e-6).fit(so[a], y[a]).predict(so[b])
obs = roc_auc_score(y, so); print(f"observed AUC (v18a OOF, pooled): {obs:.5f} | calibrated p AUC {roc_auc_score(y, p):.5f} | mean p {p.mean():.4f} vs rate {y.mean():.4f}")
rng = np.random.default_rng(0); sims = np.array([roc_auc_score(rng.random(n) < p, p) for _ in range(200)])
print(f"simulated ceiling AUC(p, y*~Bern(p)): {sims.mean():.5f} ± {sims.std():.5f}  (5–95%: {np.percentile(sims,5):.5f}–{np.percentile(sims,95):.5f})")
# per-fold view (fold sizes like the real CV)
fs = np.array([[roc_auc_score(rng.random(len(b)) < p[b], p[b]) for _, b in F] for _ in range(100)])
print("simulated per-fold mean:", fs.mean(0).round(5).tolist(), "| observed per-fold:", [round(roc_auc_score(y[b], so[b]), 5) for _, b in F])
