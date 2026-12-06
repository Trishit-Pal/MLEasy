import numpy as np
from scipy import stats
from statsmodels.stats import weightstats as sm_weightstats

a = np.array([18.0, 21.0, 19.0, 24.0, 20.0, 22.0])
b = np.array([14.0, 17.0, 15.0, 16.0, 18.0, 15.0])

# ---- 1. Welch two-sample t-test (SciPy + statsmodels) ----
res_t = stats.ttest_ind(a, b, equal_var=False)
t_sm, p_sm, df_sm = sm_weightstats.ttest_ind(a, b, usevar="unequal")
print(f"scipy Welch t: t = {res_t.statistic:.4f}, df = {res_t.df:.4f}, p = {res_t.pvalue:.4f}")
print(f"statsmodels Welch t: t = {t_sm:.4f}, df = {df_sm:.4f}, p = {p_sm:.4f}")

# ---- 2. Mann-Whitney U and Outlier check ----
mw = stats.mannwhitneyu(a, b, method="asymptotic", use_continuity=False)
b_outlier = np.array([14.0, 17.0, 15.0, 16.0, 18.0, 50.0])
res_t_out = stats.ttest_ind(a, b_outlier, equal_var=False)
mw_out = stats.mannwhitneyu(a, b_outlier, method="asymptotic", use_continuity=False)
print(f"mann-whitney: U = {mw.statistic:.1f}, p = {mw.pvalue:.4f}")
print(f"with +35 outlier in B: Welch p = {res_t_out.pvalue:.4f}, Mann-Whitney p = {mw_out.pvalue:.4f}")

# ---- 3. 2x2 Chi-square contingency test (without Yates continuity correction) ----
obs = np.array([[28, 12], [16, 24]])
chi2_res = stats.chi2_contingency(obs, correction=False)
print(f"chi2_contingency: chi2 = {chi2_res.statistic:.4f}, df = {chi2_res.dof}, p = {chi2_res.pvalue:.4f}")
