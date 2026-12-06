import itertools
import numpy as np

# ---- 1. Seeded nonparametric bootstrap percentile CI for mean and median ----
group_a = np.array([24.0, 28.0, 22.0, 31.0, 27.0, 25.0])
group_b = np.array([19.0, 21.0, 17.0, 22.0, 20.0, 18.0])
rng = np.random.default_rng(42)
n_a = len(group_a)
boot_means = np.array([float(np.mean(rng.choice(group_a, size=n_a, replace=True))) for _ in range(1000)])
boot_medians = np.array([float(np.median(rng.choice(group_a, size=n_a, replace=True))) for _ in range(1000)])
ci_mean = np.quantile(boot_means, [0.025, 0.975])
ci_median = np.quantile(boot_medians, [0.025, 0.975])
print(f"bootstrap mean:   obs = {np.mean(group_a):.2f}, SE = {np.std(boot_means, ddof=1):.3f}, 95% CI = [{ci_mean[0]:.2f}, {ci_mean[1]:.2f}]")
print(f"bootstrap median: obs = {np.median(group_a):.2f}, SE = {np.std(boot_medians, ddof=1):.3f}, 95% CI = [{ci_median[0]:.2f}, {ci_median[1]:.2f}]")

# ---- 2. Exact enumeration of all C(12, 6) = 924 two-sided permutation splits ----
obs_diff = float(np.mean(group_a) - np.mean(group_b))
pooled = list(group_a) + list(group_b)
total_sum = sum(pooled)
extreme = 0
total_splits = 0
for subset in itertools.combinations(pooled, n_a):
    sum_a = sum(subset)
    diff = sum_a / n_a - (total_sum - sum_a) / len(group_b)
    total_splits += 1
    if abs(diff) >= abs(obs_diff) - 1e-12:
        extreme += 1
exact_p = extreme / total_splits
print(f"exact permutation: diff = {obs_diff:.4f}, extreme = {extreme}/{total_splits}, p = {exact_p:.4f}")
