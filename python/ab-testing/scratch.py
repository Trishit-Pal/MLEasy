import math
import numpy as np

# ---- 1. Sample size per arm and MDE for a two-proportion A/B test ----
p0, mde = 0.10, 0.02
p1 = p0 + mde
p_bar = 0.5 * (p0 + p1)
z_alpha = 1.959963984540054   # alpha = 0.05 two-sided
z_beta = 0.8416212335729143   # power = 0.80
n_exact = ((z_alpha * math.sqrt(2 * p_bar * (1 - p_bar)) + z_beta * math.sqrt(p0 * (1 - p0) + p1 * (1 - p1))) / mde) ** 2
n_per_arm = math.ceil(n_exact)
n_half_mde = math.ceil(((z_alpha * math.sqrt(2 * 0.105 * 0.895) + z_beta * math.sqrt(0.10 * 0.90 + 0.11 * 0.89)) / 0.01) ** 2)
print(f"sample size (+2pp MDE from 10%): {n_per_arm} per arm (halving MDE to +1pp needs {n_half_mde} per arm)")

# ---- 2. Pooled two-proportion z-test and 95% treatment difference CI ----
n_a, k_a = 4000, 400
n_b, k_b = 4000, 488
p_a, p_b = k_a / n_a, k_b / n_b
diff = p_b - p_a
p_pool = (k_a + k_b) / (n_a + n_b)
se_pool = math.sqrt(p_pool * (1 - p_pool) * (1 / n_a + 1 / n_b))
z_stat = diff / se_pool
phi = lambda z: 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))
p_val = 2.0 * (1.0 - phi(abs(z_stat)))
se_unpooled = math.sqrt(p_a * (1 - p_a) / n_a + p_b * (1 - p_b) / n_b)
ci_low, ci_high = diff - z_alpha * se_unpooled, diff + z_alpha * se_unpooled
print(f"A/B result: diff = +{diff * 100:.2f}pp, z = {z_stat:.4f}, p = {p_val:.4f}, 95% CI = [{ci_low:.4f}, {ci_high:.4f}]")
