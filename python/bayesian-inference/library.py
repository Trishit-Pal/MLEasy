from scipy import stats

# ---- Beta-Binomial exact posterior quantiles & MAP with scipy.stats.beta ----
a0, b0 = 2, 2
k, n = 14, 20
post = stats.beta(a0 + k, b0 + (n - k))
ci_95 = post.interval(0.95)
flat = stats.beta(1 + k, 1 + (n - k))
flat_mode = (1 + k - 1) / (1 + 1 + n - 2)
print(f"scipy Beta(16, 8): mean = {post.mean():.4f}, 95% CI = [{ci_95[0]:.4f}, {ci_95[1]:.4f}]")
print(f"flat prior Beta(1, 1) -> Beta(15, 7) MAP = {flat_mode:.4f}")
