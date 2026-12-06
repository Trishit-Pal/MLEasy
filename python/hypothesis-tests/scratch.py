import math
import numpy as np

# ---- 1. One-sample two-sided z-test and statistical power ----
mu0, sigma, x_bar, n, alpha = 50.0, 10.0, 54.0, 25, 0.05
se = sigma / math.sqrt(n)
z_stat = (x_bar - mu0) / se
phi = lambda z: 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))
p_z = 2.0 * (1.0 - phi(abs(z_stat)))
z_crit = 1.959963984540054
shift = abs(x_bar - mu0) / se
power_z = (1.0 - phi(z_crit - shift)) + phi(-z_crit - shift)
print(f"one-sample z-test: SE = {se:.2f}, z = {z_stat:.4f}, p = {p_z:.4f}, power = {power_z:.4f}")

# ---- 2. Benjamini-Hochberg FDR vs Bonferroni across m = 8 tests ----
pvals = [0.001, 0.008, 0.015, 0.042, 0.049, 0.120, 0.450, 0.810]
m = len(pvals)
bonf_cut = alpha / m
order = sorted(range(m), key=lambda i: pvals[i])
bh_sorted = [0.0] * m
for rank_idx in range(m - 1, -1, -1):
    scaled = min(1.0, pvals[order[rank_idx]] * m / (rank_idx + 1))
    bh_sorted[rank_idx] = scaled if rank_idx == m - 1 else min(bh_sorted[rank_idx + 1], scaled)
bh_adj = [0.0] * m
for rank_idx, orig_idx in enumerate(order):
    bh_adj[orig_idx] = bh_sorted[rank_idx]
print(f"bonferroni cutoff = {bonf_cut:.5f}, rejected = {[p <= bonf_cut for p in pvals]}")
print(f"BH adjusted q = {[round(q, 4) for q in bh_adj]}")
print(f"BH rejected = {[q <= alpha for q in bh_adj]}")
