import numpy as np
from scipy import stats
from statsmodels.stats.proportion import proportion_confint
from statsmodels.stats.weightstats import DescrStatsW

# ---- 1. Student-t CI with SciPy and statsmodels ----
commute = np.array([12.0, 14.0, 15.0, 16.0, 18.0, 18.0, 22.0, 25.0, 31.0])
mean = float(np.mean(commute))
se = float(stats.sem(commute, ddof=1))
ci_scipy = stats.t.interval(0.95, df=len(commute) - 1, loc=mean, scale=se)
ci_sm = DescrStatsW(commute).tconfint_mean(alpha=0.05)
print(f"scipy Student-t 95% CI: [{ci_scipy[0]:.4f}, {ci_scipy[1]:.4f}]")
print(f"statsmodels tconfint_mean: [{ci_sm[0]:.4f}, {ci_sm[1]:.4f}]")

# ---- 2. Proportion CIs with statsmodels ----
for k, total, label in ((64, 100, "typical"), (2, 25, "rare")):
    wald = proportion_confint(k, total, alpha=0.05, method="normal")
    wilson = proportion_confint(k, total, alpha=0.05, method="wilson")
    print(f"statsmodels {label} ({k}/{total}): Wald [{wald[0]:.4f}, {wald[1]:.4f}] | Wilson [{wilson[0]:.4f}, {wilson[1]:.4f}]")
