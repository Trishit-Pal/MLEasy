import numpy as np
from statsmodels.regression.linear_model import OLS
from statsmodels.tools import add_constant

hours = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0])
scores = np.array([52.0, 57.0, 63.0, 68.0, 72.0, 79.0, 82.0, 91.0])

# ---- 1. statsmodels OLS table, confidence intervals and F-test ----
fit = OLS(scores, add_constant(hours)).fit()
ci = fit.conf_int(alpha=0.05)
print(f"statsmodels intercept: {fit.params[0]:.4f} (SE {fit.bse[0]:.4f}, t {fit.tvalues[0]:.3f}, p {fit.pvalues[0]:.4e}) CI [{ci[0][0]:.3f}, {ci[0][1]:.3f}]")
print(f"statsmodels slope:     {fit.params[1]:.4f} (SE {fit.bse[1]:.4f}, t {fit.tvalues[1]:.3f}, p {fit.pvalues[1]:.4e}) CI [{ci[1][0]:.3f}, {ci[1][1]:.3f}]")
print(f"statsmodels R2 = {fit.rsquared:.4f}, adj R2 = {fit.rsquared_adj:.4f}, F = {fit.fvalue:.2f}, p(F) = {fit.f_pvalue:.4e}")

# ---- 2. Mean confidence band vs prediction interval at x = 4.5 (middle) and x = 8.0 (edge) ----
pred = fit.get_prediction([[1.0, 4.5], [1.0, 8.0]]).summary_frame(alpha=0.05)
for label, row in zip(("x=4.5", "x=8.0"), pred.itertuples()):
    print(f"{label}: fit={row.mean:.2f}, mean CI=[{row.mean_ci_lower:.2f}, {row.mean_ci_upper:.2f}], pred PI=[{row.obs_ci_lower:.2f}, {row.obs_ci_upper:.2f}]")
