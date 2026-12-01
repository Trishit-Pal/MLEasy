import math
import numpy as np
from scipy import stats

# ---- 1. Counting with the standard math library ----
arr_5_2 = math.perm(5, 2)
comb_5_2 = math.comb(5, 2)
comb_10_3 = math.comb(10, 3)
print(f"math.perm(5, 2) = {arr_5_2}, math.comb(5, 2) = {comb_5_2}, math.comb(10, 3) = {comb_10_3}")

# ---- 2. Four discrete distributions with scipy.stats ----
bern = stats.bernoulli(0.3)
binom = stats.binom(10, 0.3)
geom = stats.geom(0.3)         # starts at k = 1 (number of tries up to first success)
pois = stats.poisson(3)

print(f"bernoulli: p(1) = {bern.pmf(1):.4f}, mean = {bern.mean():.2f}, var = {bern.var():.4f}")
print(f"binomial: p(3) = {binom.pmf(3):.4f}, F(3) = {binom.cdf(3):.4f}, mean = {binom.mean():.2f}, var = {binom.var():.4f}")
print(f"geometric: p(3) = {geom.pmf(3):.4f}, F(3) = {geom.cdf(3):.4f}, mean = {geom.mean():.4f}, var = {geom.var():.4f}")
print(f"poisson: p(2) = {pois.pmf(2):.4f}, F(3) = {pois.cdf(3):.4f}, mean = {pois.mean():.2f}, var = {pois.var():.2f}")
print(f"binomial median (ppf 0.5) = {int(binom.ppf(0.5))}, poisson 95th percentile = {int(pois.ppf(0.95))}")

# ---- 3. Seeded draws with SciPy ----
draws = binom.rvs(size=1000, random_state=42)
print(f"1000 seeded scipy binomial draws mean = {np.mean(draws):.4f}")
