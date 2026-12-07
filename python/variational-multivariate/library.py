import math
import numpy as np
from scipy import optimize, stats

z = np.linspace(-5.0, 5.0, 401)
log_z = math.log(2.4)
p_dens = 0.40 * stats.norm.pdf(z, -2.2, 0.50) + 0.60 * stats.norm.pdf(z, 2.0, 0.55)
p = p_dens / p_dens.sum()


def rev_kl(theta):
    q_dens = stats.norm.pdf(z, theta[0], theta[1])
    q = q_dens / q_dens.sum()
    return float(np.sum(np.where(q > 1e-18, q * np.log(np.maximum(q, 1e-18) / np.maximum(p, 1e-18)), 0.0)))


def fwd_kl(theta):
    q_dens = stats.norm.pdf(z, theta[0], theta[1])
    q = q_dens / q_dens.sum()
    return float(np.sum(np.where(p > 1e-18, p * np.log(np.maximum(p, 1e-18) / np.maximum(q, 1e-18)), 0.0)))


opt_mode = optimize.minimize(rev_kl, x0=[2.0, 0.55], bounds=[(-4.0, 4.0), (0.2, 3.0)])
opt_mass = optimize.minimize(fwd_kl, x0=[0.3, 2.0], bounds=[(-4.0, 4.0), (0.2, 3.0)])
print(f"SciPy mode-seeking:  mu={opt_mode.x[0]:.3f}, sigma={opt_mode.x[1]:.3f}, ELBO={log_z - opt_mode.fun:+.4f}")
print(f"SciPy mass-covering: mu={opt_mass.x[0]:.3f}, sigma={opt_mass.x[1]:.3f}, min KL(p||q)={opt_mass.fun:.4f}")
