import math
import numpy as np

# ---- 1. Student-t 95% confidence interval for commute times (n = 9, df = 8) ----
commute = np.array([12.0, 14.0, 15.0, 16.0, 18.0, 18.0, 22.0, 25.0, 31.0])
n = len(commute)
mean = float(np.mean(commute))
sd = float(np.std(commute, ddof=1))
se = sd / math.sqrt(n)
t_crit_95 = 2.3060041350333704   # exact two-sided 95% quantile for df = 8
margin = t_crit_95 * se
ci_low, ci_high = mean - margin, mean + margin
print(f"commute 95% Student-t CI: mean = {mean:.2f}, SE = {se:.4f}, t* = {t_crit_95:.4f}, [{ci_low:.4f}, {ci_high:.4f}]")

# ---- 2. Wald vs Wilson 95% confidence intervals for proportions ----
z_95 = 1.959963984540054
for k, total, label in ((64, 100, "typical"), (2, 25, "rare")):
    p_hat = k / total
    se_p = math.sqrt(p_hat * (1 - p_hat) / total)
    wald = (p_hat - z_95 * se_p, p_hat + z_95 * se_p)
    z2 = z_95 * z_95
    denom = 1 + z2 / total
    center = (p_hat + z2 / (2 * total)) / denom
    half = z_95 * math.sqrt(p_hat * (1 - p_hat) / total + z2 / (4 * total * total)) / denom
    wilson = (center - half, center + half)
    print(f"{label} ({k}/{total}): Wald [{wald[0]:.4f}, {wald[1]:.4f}] | Wilson [{wilson[0]:.4f}, {wilson[1]:.4f}]")
