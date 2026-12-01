import math
import numpy as np

rng = np.random.default_rng(42)

# ---- 1. Law of large numbers: coin flip share settles near 0.5 ----
flips_10 = rng.integers(0, 2, size=10)
flips_100 = rng.integers(0, 2, size=100)
flips_10000 = rng.integers(0, 2, size=10000)
print(f"coin heads share: 10 flips = {flips_10.mean():.2f}, 100 = {flips_100.mean():.2f}, 10,000 = {flips_10000.mean():.4f}")

# ---- 2. Sampling distribution of the mean & standard error (Exp(1): mu=1, sigma=1) ----
mu, sigma, n = 1.0, 1.0, 25
se_25 = sigma / math.sqrt(n)
se_100 = sigma / math.sqrt(100)
die_se_25 = math.sqrt(35 / 12) / 5

samples = rng.exponential(scale=1.0, size=(5000, n))
means = samples.mean(axis=1)
emp_mean = float(means.mean())
emp_se = float(means.std(ddof=0))
share_within_1se = float(np.mean((means >= 0.8) & (means <= 1.2)))
share_above_2se = float(np.mean(means >= 1.4))

print(f"Exp(1), n=25: theory mean = {mu:.2f}, SE = {se_25:.2f}; 5,000 sample means -> mean = {emp_mean:.4f}, spread = {emp_se:.4f}")
print(f"share in [0.8, 1.2] = {share_within_1se:.4f}, share >= 1.4 = {share_above_2se:.4f}")
print(f"n=100 SE = {se_100:.2f}, fair die n=25 SE = {die_se_25:.4f}")

# ---- 3. Sampling methods with rng.choice ----
ids = np.arange(1, 21)
simple_random = np.sort(rng.choice(ids, size=4, replace=False))
systematic = ids[1::5]  # start at index 1, take every 5th item
print(f"simple random sample = {simple_random.tolist()}, systematic = {systematic.tolist()}")
