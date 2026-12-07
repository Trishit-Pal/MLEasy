import math
import numpy as np
from scipy import stats
from sklearn.metrics import mutual_info_score

# ---- Entropy & KL divergence with scipy.stats.entropy ----
p = np.array([0.5, 0.25, 0.15, 0.10], dtype=float)
q = np.array([0.25, 0.25, 0.25, 0.25], dtype=float)
h_p = float(stats.entropy(p, base=2))
kl_pq = float(stats.entropy(p, q, base=2))
kl_qp = float(stats.entropy(q, p, base=2))
print(f"scipy.stats: H(P) = {h_p:.4f}, KL(P||Q) = {kl_pq:.4f}, KL(Q||P) = {kl_qp:.4f}")

# ---- Mutual information with scikit-learn (nats -> bits by / ln 2) ----
joint = np.array([[28, 4, 2], [4, 24, 6], [2, 6, 24]], dtype=float)
mi_bits = float(mutual_info_score(None, None, contingency=joint) / math.log(2))

rng = np.random.default_rng(42)
xs = np.linspace(-1.0, 1.0, 120)
ys = 1.6 * xs * xs - 0.6 + 0.08 * rng.normal(size=120)
hist, _, _ = np.histogram2d(xs, ys, bins=6)
u_mi = float(mutual_info_score(None, None, contingency=hist) / math.log(2))
print(f"sklearn joint I(X; Y) = {mi_bits:.4f} bits, U-curve MI = {u_mi:.4f} bits")
