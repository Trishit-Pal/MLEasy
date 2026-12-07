"""Reference numbers for Milestone 11 lessons:
- Markov chains & Monte Carlo
- Bayesian inference (Beta-Binomial + Law of Total Probability)
- A/B testing sample size, MDE & two-proportion test (statsmodels)
- A/B pitfalls (multiple metrics formula)
- ROC, AUC, calibration curves, Brier score & log loss (scikit-learn)
"""
import math


def _markov(np) -> dict:
    p_mat = np.array(
        [
            [0.7, 0.2, 0.1],
            [0.3, 0.4, 0.3],
            [0.2, 0.3, 0.5],
        ],
        dtype=float,
    )
    start = np.array([1.0, 0.0, 0.0])
    step1 = (start @ np.linalg.matrix_power(p_mat, 1)).tolist()
    step5 = (start @ np.linalg.matrix_power(p_mat, 5)).tolist()
    step20 = (start @ np.linalg.matrix_power(p_mat, 20)).tolist()

    eigvals, eigvecs = np.linalg.eig(p_mat.T)
    idx = int(np.argmin(np.abs(eigvals - 1.0)))
    pi_vec = np.real(eigvecs[:, idx])
    pi_vec = pi_vec / np.sum(pi_vec)
    assert np.allclose(pi_vec @ p_mat, pi_vec, atol=1e-12)

    return {
        "matrix": p_mat.tolist(),
        "start": start.tolist(),
        "step1": step1,
        "step5": step5,
        "step20": step20,
        "stationary": pi_vec.tolist(),
    }


def _bayesian(stats) -> dict:
    a0, b0 = 2.0, 2.0
    k, n = 14, 20
    a_post, b_post = a0 + k, b0 + (n - k)
    dist = stats.beta(a_post, b_post)
    xs = [0.2, 0.4, 0.6, (a_post - 1) / (a_post + b_post - 2), 0.8]
    ci_95 = [float(dist.ppf(0.025)), float(dist.ppf(0.975))]

    # Law of Total Probability screening example
    prev, sens, fpr = 0.02, 0.95, 0.05
    p_pos = prev * sens + (1 - prev) * fpr
    p_disease_given_pos = (prev * sens) / p_pos

    return {
        "prior": [a0, b0],
        "k": k,
        "n": n,
        "posterior": [a_post, b_post],
        "mean": float(dist.mean()),
        "mode": float((a_post - 1) / (a_post + b_post - 2)),
        "variance": float(dist.var()),
        "ci95": ci_95,
        "xs": xs,
        "pdf": [float(v) for v in dist.pdf(xs)],
        "flatMode": float((1 + k - 1) / (1 + 1 + n - 2)),
        "totalProbability": {
            "prevalence": prev,
            "sensitivity": sens,
            "fpr": fpr,
            "pPositive": p_pos,
            "pDiseaseGivenPositive": p_disease_given_pos,
        },
    }


def _ab_testing(stats, sm_prop) -> dict:
    p0, mde, alpha, power = 0.10, 0.02, 0.05, 0.80
    p1 = p0 + mde
    p_bar = 0.5 * (p0 + p1)
    z_a = float(stats.norm.ppf(1 - alpha / 2))
    z_b = float(stats.norm.ppf(power))
    n_exact = ((z_a * math.sqrt(2 * p_bar * (1 - p_bar)) + z_b * math.sqrt(p0 * (1 - p0) + p1 * (1 - p1))) / mde) ** 2
    n_per_arm = math.ceil(n_exact)

    # MDE at n = 4000 via bisection matching sample size formula
    lo, hi = 0.001, 0.4
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        pm = p0 + mid
        pb = 0.5 * (p0 + pm)
        req = ((z_a * math.sqrt(2 * pb * (1 - pb)) + z_b * math.sqrt(p0 * (1 - p0) + pm * (1 - pm))) / mid) ** 2
        if req > 4000:
            lo = mid
        else:
            hi = mid
    mde_4000 = 0.5 * (lo + hi)

    n_a, k_a = 4000, 400
    n_b, k_b = 4000, 488
    z_stat, p_val = sm_prop.proportions_ztest([k_b, k_a], [n_b, n_a])
    ci_low, ci_high = sm_prop.confint_proportions_2indep(k_b, n_b, k_a, n_a, method="wald")

    m_metrics = 10
    any_false_win_10 = 1.0 - (1.0 - 0.05) ** m_metrics
    return {
        "sampleSize": {"p0": p0, "mde": mde, "alpha": alpha, "power": power, "nExact": n_exact, "nPerArm": n_per_arm},
        "mdeAt4000": mde_4000,
        "experiment": {
            "nA": n_a,
            "kA": k_a,
            "nB": n_b,
            "kB": k_b,
            "diff": k_b / n_b - k_a / n_a,
            "zStat": float(z_stat),
            "pValue": float(p_val),
            "ci95": [float(ci_low), float(ci_high)],
        },
        "multipleMetrics": {"m": m_metrics, "alpha": 0.05, "expectedFalseWins": m_metrics * 0.05, "anyFalseWinProb": any_false_win_10},
    }


def _roc_calibration(np, metrics, calibration_curve) -> dict:
    y_true = np.array([0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1], dtype=int)
    p_over = np.array([0.02, 0.04, 0.08, 0.15, 0.82, 0.90, 0.12, 0.72, 0.86, 0.94, 0.97, 0.99], dtype=float)
    # Temperature scaling T = 2.0 softens sharp logits toward 0.5
    logits = np.log(p_over / (1.0 - p_over))
    p_calib = 1.0 / (1.0 + np.exp(-logits / 2.0))

    prob_true_over, prob_pred_over = calibration_curve(y_true, p_over, n_bins=3, strategy="uniform")
    prob_true_cal, prob_pred_cal = calibration_curve(y_true, p_calib, n_bins=3, strategy="uniform")

    tpr, fpr = 0.90, 0.05
    prec_50 = (tpr * 0.50) / (tpr * 0.50 + fpr * 0.50)
    prec_01 = (tpr * 0.01) / (tpr * 0.01 + fpr * 0.99)

    return {
        "yTrue": y_true.tolist(),
        "pOver": p_over.tolist(),
        "pCalib": p_calib.tolist(),
        "aucOver": float(metrics.roc_auc_score(y_true, p_over)),
        "aucCalib": float(metrics.roc_auc_score(y_true, p_calib)),
        "brierOver": float(metrics.brier_score_loss(y_true, p_over)),
        "brierCalib": float(metrics.brier_score_loss(y_true, p_calib)),
        "logLossOver": float(metrics.log_loss(y_true, p_over)),
        "logLossCalib": float(metrics.log_loss(y_true, p_calib)),
        "binsOver": {"probTrue": prob_true_over.tolist(), "probPred": prob_pred_over.tolist()},
        "binsCalib": {"probTrue": prob_true_cal.tolist(), "probPred": prob_pred_cal.tolist()},
        "imbalance": {"tpr": tpr, "fpr": fpr, "precisionAt50": prec_50, "precisionAt1": prec_01},
    }


def experiments() -> dict:
    import numpy as np
    from scipy import stats
    from sklearn import calibration, metrics
    from statsmodels.stats import proportion as sm_prop

    return {
        "markov": _markov(np),
        "bayesian": _bayesian(stats),
        "abTesting": _ab_testing(stats, sm_prop),
        "rocCalibration": _roc_calibration(np, metrics, calibration.calibration_curve),
    }
