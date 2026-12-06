import math
import numpy as np
from scipy import stats

group_a = np.array([24.0, 28.0, 22.0, 31.0, 27.0, 25.0])
group_b = np.array([19.0, 21.0, 17.0, 22.0, 20.0, 18.0])

# ---- 1. SciPy seeded bootstrap confidence intervals (percentile method) ----
boot_mean = stats.bootstrap((group_a,), np.mean, n_resamples=1000, method="percentile", random_state=42)
boot_med = stats.bootstrap((group_a,), np.median, n_resamples=1000, method="percentile", random_state=42)
print(f"scipy bootstrap mean:   SE = {boot_mean.standard_error:.3f}, 95% CI = [{boot_mean.confidence_interval.low:.2f}, {boot_mean.confidence_interval.high:.2f}]")
print(f"scipy bootstrap median: SE = {boot_med.standard_error:.3f}, 95% CI = [{boot_med.confidence_interval.low:.2f}, {boot_med.confidence_interval.high:.2f}]")

# ---- 2. SciPy exact permutation test ----
perm = stats.permutation_test(
    (group_a, group_b),
    lambda x, y, axis=-1: np.mean(x, axis=axis) - np.mean(y, axis=axis),
    permutation_type="independent",
    alternative="two-sided",
    n_resamples=math.inf,
)
print(f"scipy exact permutation: statistic = {perm.statistic:.4f}, p = {perm.pvalue:.4f}")
