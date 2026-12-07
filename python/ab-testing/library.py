from statsmodels.stats import proportion as sm_prop

# ---- Two-proportion z-test and difference CI with statsmodels ----
n_a, k_a = 4000, 400
n_b, k_b = 4000, 488
z_stat, p_val = sm_prop.proportions_ztest([k_b, k_a], [n_b, n_a])
ci_low, ci_high = sm_prop.confint_proportions_2indep(k_b, n_b, k_a, n_a, method="wald")
print(f"statsmodels proportions_ztest: z = {z_stat:.4f}, p = {p_val:.4f}")
print(f"statsmodels 95% treatment CI:  [{ci_low:.4f}, {ci_high:.4f}]")
