import numpy as np
from scipy import stats

# Note: scipy.stats.uniform uses loc=a and scale=b-a; expon and gamma use scale=1/rate.
unif = stats.uniform(loc=1, scale=4)
expon = stats.expon(scale=1 / 1.0)
gam = stats.gamma(a=3, scale=1 / 1.0)
bet = stats.beta(2, 5)

print(f"uniform [1, 5]: pdf(2) = {unif.pdf(2):.2f}, P(1.5 <= X <= 3.5) = {unif.cdf(3.5) - unif.cdf(1.5):.2f}, mean = {unif.mean():.2f}")
print(f"exponential (rate=1): pdf(1) = {expon.pdf(1):.4f}, cdf(1) = {expon.cdf(1):.4f}, P(T > 2) = {expon.sf(2):.4f}")
print(f"gamma (shape=3, rate=1): pdf(2) = {gam.pdf(2):.4f}, P(1 <= X <= 5) = {gam.cdf(5) - gam.cdf(1):.4f}, mean = {gam.mean():.2f}")
print(f"beta (a=2, b=5): pdf(0.2) = {bet.pdf(0.2):.4f}, P(0.1 <= X <= 0.5) = {bet.cdf(0.5) - bet.cdf(0.1):.4f}, mean = {bet.mean():.4f}")
print(f"beta 95th percentile (ppf 0.95) = {bet.ppf(0.95):.4f}")

rng = np.random.default_rng(42)
beta_draws = bet.rvs(size=2000, random_state=rng)
print(f"2000 beta draws mean = {beta_draws.mean():.4f}")
