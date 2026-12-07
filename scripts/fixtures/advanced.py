"""Reference numbers for Milestone 12 lessons:
- Information theory: Shannon entropy, KL divergence, constrained MaxEnt, Mutual Information
- Time series foundations: AR(1)/seasonal/trend ACF, chronological split, Naive & MA baselines
- Variational inference: bimodal target posterior, reverse KL(q||p), forward KL(p||q), ELBO & grid optima
"""
import math


def _info_theory(np, stats, mutual_info_score) -> dict:
    p = [0.5, 0.25, 0.15, 0.10]
    q = [0.25, 0.25, 0.25, 0.25]
    h_p = float(stats.entropy(p, base=2))
    kl_pq = float(stats.entropy(p, q, base=2))
    kl_qp = float(stats.entropy(q, p, base=2))

    # Constrained MaxEnt on outcomes {0, 1, 2, 3} with mean = 2.0
    xs_sup = np.array([0.0, 1.0, 2.0, 3.0])
    lo, hi = -30.0, 30.0
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        w = np.exp(mid * xs_sup)
        w /= w.sum()
        if float((w * xs_sup).sum()) < 2.0:
            lo = mid
        else:
            hi = mid
    maxent_p = (np.exp(0.5 * (lo + hi) * xs_sup) / np.exp(0.5 * (lo + hi) * xs_sup).sum()).tolist()

    # Exact joint table mutual information (bits)
    joint = np.array([[28, 4, 2], [4, 24, 6], [2, 6, 24]], dtype=float)
    mi_bits = float(mutual_info_score(None, None, contingency=joint) / math.log(2))

    # Non-linear U-curve: Pearson r vs binned MI
    n = 120
    rng = np.random.default_rng(42)
    xs = np.linspace(-1.0, 1.0, n)
    ys = 1.6 * xs * xs - 0.6 + 0.08 * rng.normal(size=n)
    hist, _, _ = np.histogram2d(xs, ys, bins=6)
    u_mi = float(mutual_info_score(None, None, contingency=hist) / math.log(2))
    u_r = float(np.corrcoef(xs, ys)[0, 1])

    return {
        "p": p,
        "q": q,
        "hP": h_p,
        "klPQ": kl_pq,
        "klQP": kl_qp,
        "maxentMean2": maxent_p,
        "maxentMean2Entropy": float(stats.entropy(maxent_p, base=2)),
        "jointTable": joint.tolist(),
        "jointMiBits": mi_bits,
        "uCurvePearsonR": u_r,
        "uCurveMiBits": u_mi,
    }


def _time_series(np, sm_acf) -> dict:
    # Small deterministic series matching statsmodels acf(..., fft=False)
    series = [1.2, 1.8, 1.5, 0.9, 0.4, -0.3, -0.8, -0.4, 0.2, 0.9, 1.4, 1.9, 1.3, 0.7, 0.1, -0.5]
    acf_vals = sm_acf(np.array(series), nlags=6, fft=False)[1:].tolist()
    train = series[:12]
    test = series[12:]
    naive = [train[-1]] * len(test)
    ma3_val = float(np.mean(train[-3:]))
    ma3 = [ma3_val] * len(test)
    naive_mae = float(np.mean(np.abs(np.array(test) - np.array(naive))))
    ma3_mae = float(np.mean(np.abs(np.array(test) - np.array(ma3))))
    return {
        "series": series,
        "acf6": acf_vals,
        "train": train,
        "test": test,
        "naiveMae": naive_mae,
        "ma3Mae": ma3_mae,
    }


def _variational(np, stats, minimize) -> dict:
    z = np.linspace(-5.0, 5.0, 401)
    log_z = math.log(2.4)
    p_dens = 0.40 * stats.norm.pdf(z, -2.2, 0.50) + 0.60 * stats.norm.pdf(z, 2.0, 0.55)
    p = p_dens / p_dens.sum()

    def metrics(mu: float, sigma: float) -> dict:
        q_dens = stats.norm.pdf(z, mu, sigma)
        q = q_dens / q_dens.sum()
        rev = float(np.sum(np.where(q > 1e-18, q * np.log(np.maximum(q, 1e-18) / np.maximum(p, 1e-18)), 0.0)))
        fwd = float(np.sum(np.where(p > 1e-18, p * np.log(np.maximum(p, 1e-18) / np.maximum(q, 1e-18)), 0.0)))
        return {"mu": float(mu), "sigma": float(sigma), "reverseKl": rev, "forwardKl": fwd, "elbo": log_z - rev}

    res_rev = minimize(lambda th: metrics(th[0], th[1])["reverseKl"], x0=[2.0, 0.55], bounds=[(-4.0, 4.0), (0.2, 3.0)])
    res_fwd = minimize(lambda th: metrics(th[0], th[1])["forwardKl"], x0=[0.3, 2.0], bounds=[(-4.0, 4.0), (0.2, 3.0)])

    return {
        "logZ": log_z,
        "start": metrics(0.0, 1.5),
        "modeSeekingOpt": metrics(float(res_rev.x[0]), float(res_rev.x[1])),
        "massCoveringOpt": metrics(float(res_fwd.x[0]), float(res_fwd.x[1])),
    }


def advanced() -> dict:
    import numpy as np
    from scipy import optimize, stats
    from sklearn.metrics import mutual_info_score
    from statsmodels.tsa.stattools import acf as sm_acf

    return {
        "infoTheory": _info_theory(np, stats, mutual_info_score),
        "timeSeries": _time_series(np, sm_acf),
        "variational": _variational(np, stats, optimize.minimize),
    }
