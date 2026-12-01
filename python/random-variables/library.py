import numpy as np
from scipy import stats

# ---- 1. Discrete random variable with scipy.stats.rv_discrete ----
faces = np.array([1, 2, 3, 4, 5, 6])
loaded_p = np.array([1 / 12, 2 / 12, 2 / 12, 2 / 12, 2 / 12, 3 / 12])
die = stats.rv_discrete(name="loaded_die", values=(faces, loaded_p))

print(f"pmf: {np.round(die.pmf(faces), 4).tolist()}")
print(f"cdf: {np.round(die.cdf(faces), 4).tolist()}")
print(f"mean = {die.mean():.4f}, var = {die.var():.4f}, std = {die.std():.4f}")

throws = die.rvs(size=1000, random_state=7)
print(f"1000 seeded throws average = {throws.mean():.4f}")

# ---- 2. Continuous flat density with scipy.stats.uniform ----
wait = stats.uniform(loc=0, scale=10)         # uniform on [0, 10]
narrow = stats.uniform(loc=0, scale=0.5)      # uniform on [0, 0.5]
print(f"wait [0, 10]: pdf(3) = {wait.pdf(3):.2f}, P(2 <= W <= 5) = {wait.cdf(5) - wait.cdf(2):.2f}")
print(f"narrow [0, 0.5]: pdf(0.25) = {narrow.pdf(0.25):.2f}, P(0.1 <= U <= 0.4) = {narrow.cdf(0.4) - narrow.cdf(0.1):.2f}")
