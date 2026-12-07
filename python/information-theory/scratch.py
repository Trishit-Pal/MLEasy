import math
import numpy as np

# ---- 1. Shannon entropy & asymmetric KL divergence (bits) ----
p = np.array([0.5, 0.25, 0.15, 0.10], dtype=float)
q = np.array([0.25, 0.25, 0.25, 0.25], dtype=float)

h_p = -float(np.sum(p * np.log2(p)))
kl_pq = float(np.sum(p * np.log2(p / q)))
kl_qp = float(np.sum(q * np.log2(q / p)))
print(f"H(P) = {h_p:.4f} bits, KL(P||Q) = {kl_pq:.4f} bits, KL(Q||P) = {kl_qp:.4f} bits")

# ---- 2. Constrained MaxEnt on outcomes {0, 1, 2, 3} with E[X] = 2.0 ----
outcomes = np.array([0.0, 1.0, 2.0, 3.0])
lo, hi = -30.0, 30.0
for _ in range(80):
    mid = 0.5 * (lo + hi)
    w = np.exp(mid * outcomes)
    w /= w.sum()
    if float(np.sum(w * outcomes)) < 2.0:
        lo = mid
    else:
        hi = mid
maxent_p = np.exp(0.5 * (lo + hi) * outcomes)
maxent_p /= maxent_p.sum()
h_maxent = -float(np.sum(maxent_p * np.log2(maxent_p)))
print(f"MaxEnt(mean=2.0): {np.round(maxent_p, 4).tolist()}, H = {h_maxent:.4f} bits")

# ---- 3. Mutual information from a 3x3 joint contingency table (bits) ----
joint = np.array([[28, 4, 2], [4, 24, 6], [2, 6, 24]], dtype=float)
p_xy = joint / joint.sum()
p_x = p_xy.sum(axis=1, keepdims=True)
p_y = p_xy.sum(axis=0, keepdims=True)
mi_bits = 0.0
for r in range(3):
    for c in range(3):
        if p_xy[r, c] > 0:
            mi_bits += float(p_xy[r, c] * math.log2(p_xy[r, c] / (p_x[r, 0] * p_y[0, c])))
print(f"Joint table I(X; Y) = {mi_bits:.4f} bits")

# ---- 4. Non-linear U-curve: Pearson r near 0, Mutual Information high ----
rng = np.random.default_rng(42)
xs = np.linspace(-1.0, 1.0, 120)
ys = 1.6 * xs * xs - 0.6 + 0.08 * rng.normal(size=120)
u_r = float(np.corrcoef(xs, ys)[0, 1])
hist, _, _ = np.histogram2d(xs, ys, bins=6)
u_pxy = hist / hist.sum()
u_px = u_pxy.sum(axis=1, keepdims=True)
u_py = u_pxy.sum(axis=0, keepdims=True)
u_mi = 0.0
for r in range(6):
    for c in range(6):
        if u_pxy[r, c] > 0:
            u_mi += float(u_pxy[r, c] * math.log2(u_pxy[r, c] / (u_px[r, 0] * u_py[0, c])))
print(f"U-curve: Pearson r = {u_r:.4f}, binned MI = {u_mi:.4f} bits")
