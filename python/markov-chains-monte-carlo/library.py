import numpy as np

# ---- Exact stationary distribution via left eigenvector (pi @ P = pi) ----
P = np.array([
    [0.7, 0.2, 0.1],
    [0.3, 0.4, 0.3],
    [0.2, 0.3, 0.5],
])
eigvals, eigvecs = np.linalg.eig(P.T)
idx = int(np.argmin(np.abs(eigvals - 1.0)))
pi_vec = np.real(eigvecs[:, idx])
pi_vec = pi_vec / np.sum(pi_vec)
residual = float(np.max(np.abs(pi_vec @ P - pi_vec)))
print(f"stationary distribution: {[round(float(v), 4) for v in pi_vec]}, residual={residual:.2e}")
