import math
from scipy import stats
from statsmodels.stats.multitest import multipletests

# ---- 1. Normal tail p-value and power matching SciPy ----
mu0, sigma, x_bar, n, alpha = 50.0, 10.0, 54.0, 25, 0.05
se = sigma / math.sqrt(n)
z_stat = (x_bar - mu0) / se
p_scipy = float(2 * stats.norm.sf(abs(z_stat)))
z_crit = float(stats.norm.ppf(1 - alpha / 2))
power_scipy = float(stats.norm.sf(z_crit - abs(z_stat)) + stats.norm.cdf(-z_crit - abs(z_stat)))
print(f"scipy norm z-test: z = {z_stat:.4f}, p = {p_scipy:.4f}, power = {power_scipy:.4f}")

# ---- 2. Multiple testing with SciPy and statsmodels ----
pvals = [0.001, 0.008, 0.015, 0.042, 0.049, 0.120, 0.450, 0.810]
bh_scipy = stats.false_discovery_control(pvals, method="bh")
rej_sm, bh_sm, _, _ = multipletests(pvals, alpha=0.05, method="fdr_bh")
rej_bonf, bonf_sm, _, _ = multipletests(pvals, alpha=0.05, method="bonferroni")
print(f"scipy false_discovery_control = {[round(float(q), 4) for q in bh_scipy]}")
print(f"statsmodels BH rejected = {[bool(r) for r in rej_sm]}, Bonferroni rejected = {[bool(r) for r in rej_bonf]}")
