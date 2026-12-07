import math
import numpy as np

# ---- 1. Peeking every day in 1,000 A/A experiments with zero true effect ----
rng = np.random.default_rng(7)
looks, users_per_look, p0, alpha = 10, 50, 0.10, 0.05
naive_false_wins = 0
seq_false_wins = 0
seq_cut = alpha / looks
phi = lambda z: 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))

for _ in range(1000):
    k_a, k_b = 0, 0
    hit_naive, hit_seq = False, False
    for look in range(1, looks + 1):
        k_a += int(rng.binomial(users_per_look, p0))
        k_b += int(rng.binomial(users_per_look, p0))
        n = look * users_per_look
        p_pool = (k_a + k_b) / (2 * n)
        se = math.sqrt(max(1e-12, p_pool * (1 - p_pool) * (2.0 / n)))
        z = abs((k_b - k_a) / n) / se
        p_val = 2.0 * (1.0 - phi(z))
        if p_val <= alpha:
            hit_naive = True
        if p_val <= seq_cut:
            hit_seq = True
    naive_false_wins += int(hit_naive)
    seq_false_wins += int(hit_seq)

print(f"A/A peeking (10 looks): naive false wins = {naive_false_wins/10:.1f}%, sequential cutoff = {seq_false_wins/10:.1f}%")

# ---- 2. Checking m = 10 guardrail metrics with zero real effects ----
m = 10
expected_wins = m * alpha
prob_at_least_one = 1.0 - (1.0 - alpha) ** m
print(f"10 metrics at alpha=0.05: expected false wins = {expected_wins:.2f}, P(>= 1 false win) = {prob_at_least_one * 100:.2f}%")
