import math
import numpy as np


def area_simpson(fn, low, high, panels=2000):
    h = (high - low) / panels
    total = fn(low) + fn(high)
    for i in range(1, panels):
        total += (4 if i % 2 == 1 else 2) * fn(low + i * h)
    return total * h / 3


# ---- 1. Uniform on [1, 5] ----
a_unif, b_unif = 1.0, 5.0
unif_height = 1 / (b_unif - a_unif)
unif_area = (3.5 - 1.5) * unif_height
unif_f35 = (3.5 - a_unif) / (b_unif - a_unif)
unif_mean = (a_unif + b_unif) / 2
unif_var = (b_unif - a_unif) ** 2 / 12
print(f"uniform [1, 5]: height = {unif_height:.2f}, P(1.5 <= X <= 3.5) = {unif_area:.2f}, mean = {unif_mean:.2f}, var = {unif_var:.4f}")

# ---- 2. Exponential (rate = 1) ----
rate_exp = 1.0
exp_f1 = rate_exp * math.exp(-rate_exp * 1)
exp_cdf1 = 1 - math.exp(-rate_exp * 1)
exp_gt2 = math.exp(-rate_exp * 2)
exp_mean = 1 / rate_exp
exp_var = 1 / (rate_exp ** 2)
print(f"exponential (rate=1): f(1) = {exp_f1:.4f}, F(1) = {exp_cdf1:.4f}, P(T > 2) = {exp_gt2:.4f}, mean = {exp_mean:.2f}")

# ---- 3. Gamma (shape = 3, rate = 1) ----
shape_gam, rate_gam = 3.0, 1.0


def gamma_pdf(x):
    return math.exp(shape_gam * math.log(rate_gam) + (shape_gam - 1) * math.log(x) - rate_gam * x - math.lgamma(shape_gam)) if x > 0 else 0.0


gam_f2 = gamma_pdf(2.0)
gam_area = area_simpson(gamma_pdf, 1.0, 5.0)
gam_mean = shape_gam / rate_gam
gam_var = shape_gam / (rate_gam ** 2)
print(f"gamma (shape=3, rate=1): f(2) = {gam_f2:.4f}, P(1 <= X <= 5) = {gam_area:.4f}, mean = {gam_mean:.2f}, var = {gam_var:.2f}")

# ---- 4. Beta (a = 2, b = 5) ----
a_beta, b_beta = 2.0, 5.0


def beta_pdf(x):
    if x <= 0 or x >= 1:
        return 0.0
    log_b = math.lgamma(a_beta) + math.lgamma(b_beta) - math.lgamma(a_beta + b_beta)
    return math.exp((a_beta - 1) * math.log(x) + (b_beta - 1) * math.log1p(-x) - log_b)


beta_f02 = beta_pdf(0.2)
beta_area = area_simpson(beta_pdf, 0.1, 0.5)
beta_mean = a_beta / (a_beta + b_beta)
beta_var = (a_beta * b_beta) / (((a_beta + b_beta) ** 2) * (a_beta + b_beta + 1))
print(f"beta (a=2, b=5): f(0.2) = {beta_f02:.4f}, P(0.1 <= X <= 0.5) = {beta_area:.4f}, mean = {beta_mean:.4f}, var = {beta_var:.4f}")

# ---- 5. Seeded NumPy sampling ----
rng = np.random.default_rng(42)
unif_draws = rng.uniform(a_unif, b_unif, size=2000)
exp_draws = rng.exponential(scale=1 / rate_exp, size=2000)
print(f"2000 uniform [1, 5] draws mean = {unif_draws.mean():.4f}, 2000 exponential draws mean = {exp_draws.mean():.4f}")
