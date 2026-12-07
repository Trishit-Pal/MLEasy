from scipy import stats
from statsmodels.stats import multitest

# ---- Bonferroni vs Holm-Bonferroni correction across 10 guardrail p-values ----
guardrail_p = [0.012, 0.038, 0.085, 0.14, 0.25, 0.39, 0.52, 0.67, 0.78, 0.91]
rej_bonf, bonf_adj, _, _ = multitest.multipletests(guardrail_p, alpha=0.05, method="bonferroni")
fdr_adj = stats.false_discovery_control(guardrail_p, method="bh")
print(f"raw < 0.05 hits = {sum(p < 0.05 for p in guardrail_p)} of {len(guardrail_p)}")
print(f"Bonferroni hits = {sum(rej_bonf)}, BH min q = {min(fdr_adj):.4f}")
