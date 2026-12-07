import math
import numpy as np

# ---- 1. Law of total probability medical screening ----
prevalence = 0.02
sensitivity = 0.95
fpr = 0.05
p_positive = prevalence * sensitivity + (1.0 - prevalence) * fpr
p_disease_given_pos = (prevalence * sensitivity) / p_positive
print(f"total prob P(+) = {p_positive:.4f}, posterior P(disease | +) = {p_disease_given_pos:.4f}")

# ---- 2. Beta-Binomial conjugate update: Beta(2, 2) + 14 wins / 20 tries ----
a0, b0 = 2.0, 2.0
k, n = 14, 20
a_post = a0 + k
b_post = b0 + (n - k)
post_mean = a_post / (a_post + b_post)
post_mode = (a_post - 1.0) / (a_post + b_post - 2.0)
mle = k / n

# Evaluate unnormalized posterior on a dense grid to cross-check MAP & mean
grid = np.linspace(0.001, 0.999, 2000)
log_unnorm = (a_post - 1.0) * np.log(grid) + (b_post - 1.0) * np.log(1.0 - grid)
weights = np.exp(log_unnorm - np.max(log_unnorm))
post_probs = weights / np.sum(weights)
grid_mean = float(np.sum(grid * post_probs))
cdf = np.cumsum(post_probs)
ci_low = float(grid[int(np.searchsorted(cdf, 0.025))])
ci_high = float(grid[int(np.searchsorted(cdf, 0.975))])
print(f"Beta({int(a_post)}, {int(b_post)}): mean = {post_mean:.4f} (grid {grid_mean:.4f}), MAP = {post_mode:.4f} vs MLE = {mle:.4f}")
print(f"grid 95% credible CI = [{ci_low:.4f}, {ci_high:.4f}]")
