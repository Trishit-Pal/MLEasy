import math
import numpy as np

# ---- 1. Bernoulli maximum likelihood by grid search and exact formula ----
n_flips, k_heads = 20, 14
p_hat = k_heads / n_flips
ll_peak = k_heads * math.log(p_hat) + (n_flips - k_heads) * math.log(1 - p_hat)
ll_fair = k_heads * math.log(0.5) + (n_flips - k_heads) * math.log(0.5)
fisher_info = n_flips / (p_hat * (1 - p_hat))
se_p_hat = math.sqrt(1 / fisher_info)
print(f"bernoulli (k=14, n=20): p_hat = {p_hat:.4f}, ll(0.70) = {ll_peak:.4f}, ll(0.50) = {ll_fair:.4f}")
print(f"fisher information I(0.70) = {fisher_info:.4f}, approximate SE = {se_p_hat:.4f}")

# ---- 2. Normal MLE on the commute sample ----
commute = np.array([12.0, 14.0, 15.0, 16.0, 18.0, 18.0, 22.0, 25.0, 31.0])
n_commute = len(commute)
mu_hat = float(np.mean(commute))
sigma_mle = math.sqrt(float(np.mean((commute - mu_hat) ** 2)))
s_unbiased = math.sqrt(float(np.sum((commute - mu_hat) ** 2)) / (n_commute - 1))
gauss_ll = -0.5 * n_commute * math.log(2 * math.pi * sigma_mle ** 2) - float(np.sum((commute - mu_hat) ** 2)) / (2 * sigma_mle ** 2)
print(f"normal MLE: mu_hat = {mu_hat:.1f}, sigma_mle = {sigma_mle:.4f}, unbiased s = {s_unbiased:.4f}, ll = {gauss_ll:.4f}")
