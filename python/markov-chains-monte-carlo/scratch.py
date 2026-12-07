import math
import numpy as np

# ---- 1. 3-state Markov chain convergence ----
P = np.array([
    [0.7, 0.2, 0.1],
    [0.3, 0.4, 0.3],
    [0.2, 0.3, 0.5],
])
state = np.array([1.0, 0.0, 0.0])  # start 100% Sunny
step_1 = state @ P
step_5 = state @ np.linalg.matrix_power(P, 5)
step_20 = state @ np.linalg.matrix_power(P, 20)
print(f"markov step 1:  {[round(float(v), 4) for v in step_1]}")
print(f"markov step 5:  {[round(float(v), 4) for v in step_5]}")
print(f"markov step 20: {[round(float(v), 4) for v in step_20]}")

# ---- 2. Monte Carlo estimation of pi with N = 10,000 seeded darts ----
rng = np.random.default_rng(42)
n_darts = 10000
xs = rng.random(n_darts)
ys = rng.random(n_darts)
inside = int(np.sum(xs ** 2 + ys ** 2 <= 1.0))
pi_hat = 4.0 * inside / n_darts
p_hat = inside / n_darts
se_pi = 4.0 * math.sqrt(p_hat * (1.0 - p_hat) / n_darts)
print(f"monte carlo N=10000: inside={inside}, pi_hat={pi_hat:.4f}, SE={se_pi:.4f}")
