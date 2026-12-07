import math
import numpy as np


def norm_pdf(x, mu, sigma):
    return np.exp(-0.5 * ((x - mu) / sigma) ** 2) / (sigma * math.sqrt(2.0 * math.pi))


# ---- Bimodal posterior p(z | x) on grid [-5, 5], true log Z = ln(2.4) ----
z = np.linspace(-5.0, 5.0, 401)
log_z = math.log(2.4)
p_raw = 0.40 * norm_pdf(z, -2.2, 0.50) + 0.60 * norm_pdf(z, 2.0, 0.55)
p = p_raw / p_raw.sum()


def vi_metrics(mu, sigma):
    q_raw = norm_pdf(z, mu, sigma)
    q = q_raw / q_raw.sum()
    rev_kl = float(np.sum(np.where(q > 1e-18, q * np.log(np.maximum(q, 1e-18) / np.maximum(p, 1e-18)), 0.0)))
    fwd_kl = float(np.sum(np.where(p > 1e-18, p * np.log(np.maximum(p, 1e-18) / np.maximum(q, 1e-18)), 0.0)))
    return rev_kl, fwd_kl, log_z - rev_kl


start_rev, start_fwd, start_elbo = vi_metrics(0.0, 1.5)
mode_rev, mode_fwd, mode_elbo = vi_metrics(2.00, 0.55)
mass_rev, mass_fwd, mass_elbo = vi_metrics(0.39, 2.36)

print(f"log Z (evidence ceiling) = {log_z:.4f}")
print(f"Wide start (0, 1.5):    ELBO = {start_elbo:+.4f}, KL(q||p) = {start_rev:.4f}, KL(p||q) = {start_fwd:.4f}")
print(f"Mode-seeking (2, 0.55): ELBO = {mode_elbo:+.4f}, KL(q||p) = {mode_rev:.4f}, KL(p||q) = {mode_fwd:.4f}")
print(f"Mass-covering (0.39, 2.36): ELBO = {mass_elbo:+.4f}, KL(q||p) = {mass_rev:.4f}, KL(p||q) = {mass_fwd:.4f}")
