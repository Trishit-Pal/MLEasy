import math
import numpy as np

# ---- 1. Counting: orderings, arrangements and combinations ----
order_4 = math.factorial(4)
arr_5_2 = math.factorial(5) // math.factorial(5 - 2)
comb_5_2 = math.factorial(5) // (math.factorial(2) * math.factorial(5 - 2))
comb_10_3 = math.factorial(10) // (math.factorial(3) * math.factorial(10 - 3))
print(f"counting: 4! = {order_4}, A(5, 2) = {arr_5_2}, C(5, 2) = {comb_5_2}, C(10, 3) = {comb_10_3}")

# ---- 2. Bernoulli (p = 0.3) ----
p_bern = 0.3
bern_pmf = np.array([1 - p_bern, p_bern])
bern_mean = p_bern
bern_var = p_bern * (1 - p_bern)
print(f"bernoulli (p=0.3): pmf = {bern_pmf.tolist()}, mean = {bern_mean:.2f}, var = {bern_var:.4f}")

# ---- 3. Binomial (n = 10, p = 0.3) ----
n_bin, p_bin = 10, 0.3
bin_ks = np.arange(0, n_bin + 1)
bin_pmf = np.array([math.comb(n_bin, int(k)) * (p_bin ** int(k)) * ((1 - p_bin) ** (n_bin - int(k))) for k in bin_ks])
bin_cdf = np.cumsum(bin_pmf)
bin_mean = float(np.dot(bin_ks, bin_pmf))
bin_var = float(np.dot((bin_ks - bin_mean) ** 2, bin_pmf))
print(f"binomial (n=10, p=0.3): p(3) = {bin_pmf[3]:.4f}, F(3) = {bin_cdf[3]:.4f}, mean = {bin_mean:.2f}, var = {bin_var:.4f}")

# ---- 4. Geometric (p = 0.3, k = 1, 2, ... is the try of the first success) ----
p_geom = 0.3
geom_ks = np.arange(1, 21)
geom_pmf = np.array([((1 - p_geom) ** (int(k) - 1)) * p_geom for k in geom_ks])
geom_cdf = np.cumsum(geom_pmf)
geom_mean = 1 / p_geom
geom_var = (1 - p_geom) / (p_geom ** 2)
print(f"geometric (p=0.3): p(3) = {geom_pmf[2]:.4f}, F(3) = {geom_cdf[2]:.4f}, mean = {geom_mean:.4f}, var = {geom_var:.4f}")

# ---- 5. Poisson (rate = 3) ----
rate = 3.0
pois_ks = np.arange(0, 16)
pois_pmf = np.array([math.exp(-rate) * (rate ** int(k)) / math.factorial(int(k)) for k in pois_ks])
pois_cdf = np.cumsum(pois_pmf)
pois_mean = rate
pois_var = rate
print(f"poisson (rate=3): p(2) = {pois_pmf[2]:.4f}, F(3) = {pois_cdf[3]:.4f}, mean = {pois_mean:.2f}, var = {pois_var:.2f}")

# ---- 6. Binomial(100, 0.03) vs Poisson(3) and seeded NumPy draws ----
bin100_p3 = math.comb(100, 3) * (0.03 ** 3) * (0.97 ** 97)
rng = np.random.default_rng(42)
draws = rng.binomial(n_bin, p_bin, size=1000)
print(f"binomial(100, 0.03) p(3) = {bin100_p3:.4f} vs poisson(3) p(3) = {pois_pmf[3]:.4f}")
print(f"1000 seeded binomial draws mean = {draws.mean():.4f}")
