import math
import numpy as np

# ---- 1. Welch two-sample t-test (unequal variances) ----
a = np.array([18.0, 21.0, 19.0, 24.0, 20.0, 22.0])
b = np.array([14.0, 17.0, 15.0, 16.0, 18.0, 15.0])
mean_a, mean_b = float(np.mean(a)), float(np.mean(b))
var_a, var_b = float(np.var(a, ddof=1)), float(np.var(b, ddof=1))
term_a, term_b = var_a / len(a), var_b / len(b)
se_welch = math.sqrt(term_a + term_b)
t_welch = (mean_a - mean_b) / se_welch
df_welch = ((term_a + term_b) ** 2) / ((term_a ** 2) / (len(a) - 1) + (term_b ** 2) / (len(b) - 1))
print(f"welch t-test: diff = {mean_a - mean_b:.4f}, SE = {se_welch:.4f}, t = {t_welch:.4f}, df = {df_welch:.4f}")

# ---- 2. Mann-Whitney U statistic on ranks ----
combined = sorted([(v, 0) for v in a] + [(v, 1) for v in b], key=lambda pair: pair[0])
r1 = 0.0
tie_sum = 0.0
i = 0
while i < len(combined):
    j = i
    while j + 1 < len(combined) and combined[j + 1][0] == combined[i][0]:
        j += 1
    avg_rank = 0.5 * (i + j) + 1.0
    t_cnt = j - i + 1
    if t_cnt > 1:
        tie_sum += t_cnt ** 3 - t_cnt
    r1 += sum(avg_rank for k in range(i, j + 1) if combined[k][1] == 0)
    i = j + 1
u_a = r1 - len(a) * (len(a) + 1) / 2
print(f"mann-whitney: rank sum R_A = {r1:.1f}, U_A = {u_a:.1f}")

# ---- 3. Pearson chi-square on a 2x2 table ----
obs = np.array([[28.0, 12.0], [16.0, 24.0]])
row_totals = obs.sum(axis=1, keepdims=True)
col_totals = obs.sum(axis=0, keepdims=True)
expected = row_totals * col_totals / obs.sum()
chi2_stat = float(np.sum(((obs - expected) ** 2) / expected))
print(f"2x2 chi-square: chi2 = {chi2_stat:.4f}, df = 1, expected = {expected.tolist()}")
