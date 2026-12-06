import numpy as np
from scipy import optimize, stats

# ---- 1. Optimize Bernoulli negative log-likelihood numerically with SciPy ----
n_flips, k_heads = 20, 14
res = optimize.minimize_scalar(
    lambda p: -(k_heads * np.log(p) + (n_flips - k_heads) * np.log(1 - p)),
    bounds=(1e-6, 1 - 1e-6),
    method="bounded",
)
p_hat_opt = float(res.x)
ll_opt = -float(res.fun)
print(f"scipy numeric MLE: p_hat = {p_hat_opt:.4f}, ll(p_hat) = {ll_opt:.4f}")

# ---- 2. Fit Normal MLE with scipy.stats.norm.fit ----
commute = np.array([12.0, 14.0, 15.0, 16.0, 18.0, 18.0, 22.0, 25.0, 31.0])
mu_lib, sigma_lib = stats.norm.fit(commute)
gauss_ll_lib = float(np.sum(stats.norm.logpdf(commute, loc=mu_lib, scale=sigma_lib)))
print(f"scipy.stats.norm.fit: mu_hat = {mu_lib:.1f}, sigma_mle = {sigma_lib:.4f}, ll = {gauss_ll_lib:.4f}")
