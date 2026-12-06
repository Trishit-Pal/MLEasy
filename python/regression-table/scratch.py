import math
import numpy as np

# ---- 1. OLS coefficients, standard errors, t-stats, R^2 and F-stat from scratch ----
hours = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0])
scores = np.array([52.0, 57.0, 63.0, 68.0, 72.0, 79.0, 82.0, 91.0])
n = len(hours)
df_resid = n - 2
x_bar, y_bar = float(np.mean(hours)), float(np.mean(scores))
sxx = float(np.sum((hours - x_bar) ** 2))
sxy = float(np.sum((hours - x_bar) * (scores - y_bar)))
tss = float(np.sum((scores - y_bar) ** 2))

slope = sxy / sxx
intercept = y_bar - slope * x_bar
preds = intercept + slope * hours
residuals = scores - preds
rss = float(np.sum(residuals ** 2))
mse = rss / df_resid
sigma_hat = math.sqrt(mse)

se_slope = math.sqrt(mse / sxx)
se_intercept = math.sqrt(mse * (1.0 / n + (x_bar ** 2) / sxx))
t_slope = slope / se_slope
t_intercept = intercept / se_intercept

r_squared = 1.0 - rss / tss
adj_r_squared = 1.0 - (1.0 - r_squared) * (n - 1) / df_resid
f_stat = ((tss - rss) / 1.0) / mse
print(f"OLS params: intercept = {intercept:.4f} (SE {se_intercept:.4f}, t {t_intercept:.3f}), slope = {slope:.4f} (SE {se_slope:.4f}, t {t_slope:.3f})")
print(f"fit summary: R2 = {r_squared:.4f}, adj R2 = {adj_r_squared:.4f}, F = {f_stat:.2f}, t_slope^2 = {t_slope ** 2:.2f}, s = {sigma_hat:.4f}")
