"""Reference numbers for the statistical inference section from SciPy and statsmodels.

Every statistic computed by src/ml/inference.ts in the browser (normal quantiles,
Student-t, chi-square, F distributions, MLE curves, confidence intervals, z/t/chi2/
Mann-Whitney tests, Benjamini-Hochberg FDR, OLS regression inference tables, and exact
permutation checks) is pinned here against SciPy 1.17.1 and statsmodels 0.15.0.
"""
import math

from fixtures.common import floats


def _quantiles(stats) -> dict:
    probs = [0.005, 0.025, 0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95, 0.975, 0.995]
    return {"probs": probs, "normalPpf": floats(stats.norm.ppf(probs))}


def _student_t(stats) -> list[dict]:
    xs = [-3.0, -1.0, 0.0, 1.5, 2.5]
    probs = [0.025, 0.05, 0.95, 0.975, 0.995]
    out = []
    for df in (1, 3, 10, 30):
        out.append(
            {
                "df": df,
                "xs": xs,
                "pdf": floats(stats.t.pdf(xs, df=df)),
                "cdf": floats(stats.t.cdf(xs, df=df)),
                "probs": probs,
                "ppf": floats(stats.t.ppf(probs, df=df)),
            }
        )
    return out


def _chi_square(stats) -> list[dict]:
    xs = [0.5, 1.0, 2.0, 5.0, 10.0]
    probs = [0.9, 0.95, 0.99]
    out = []
    for df in (1, 2, 4, 8):
        out.append(
            {
                "df": df,
                "xs": xs,
                "pdf": floats(stats.chi2.pdf(xs, df=df)),
                "cdf": floats(stats.chi2.cdf(xs, df=df)),
                "probs": probs,
                "ppf": floats(stats.chi2.ppf(probs, df=df)),
            }
        )
    return out


def _f_dist(stats) -> list[dict]:
    xs = [0.5, 1.0, 2.0, 4.0, 8.0]
    out = []
    for dfn, dfd in ((1, 8), (2, 10), (3, 15)):
        out.append(
            {
                "dfn": dfn,
                "dfd": dfd,
                "xs": xs,
                "pdf": floats(stats.f.pdf(xs, dfn=dfn, dfd=dfd)),
                "cdf": floats(stats.f.cdf(xs, dfn=dfn, dfd=dfd)),
            }
        )
    return out


def _mle(np, stats) -> dict:
    n_flips, k_heads = 20, 14
    p_hat = k_heads / n_flips
    ps = [0.2, 0.5, 0.7, 0.9]
    log_likes = [k_heads * math.log(p) + (n_flips - k_heads) * math.log(1 - p) for p in ps]
    fisher_info = n_flips / (p_hat * (1 - p_hat))
    se_p_hat = math.sqrt(1 / fisher_info)

    commute = [12.0, 14.0, 15.0, 16.0, 18.0, 18.0, 22.0, 25.0, 31.0]
    arr = np.array(commute, dtype=float)
    mu_hat = float(np.mean(arr))
    sigma_mle = float(np.std(arr, ddof=0))
    s_unbiased = float(np.std(arr, ddof=1))
    gauss_ll = float(np.sum(stats.norm.logpdf(arr, loc=mu_hat, scale=sigma_mle)))
    return {
        "bernoulli": {
            "n": n_flips,
            "k": k_heads,
            "pHat": p_hat,
            "ps": ps,
            "logLikelihoods": log_likes,
            "fisherInfo": fisher_info,
            "se": se_p_hat,
        },
        "gaussian": {
            "values": commute,
            "muHat": mu_hat,
            "sigmaMle": sigma_mle,
            "sUnbiased": s_unbiased,
            "logLikelihood": gauss_ll,
        },
    }


def _confidence_intervals(np, stats, DescrStatsW, proportion_confint) -> dict:
    commute = np.array([12.0, 14.0, 15.0, 16.0, 18.0, 18.0, 22.0, 25.0, 31.0])
    mean = float(np.mean(commute))
    sd = float(np.std(commute, ddof=1))
    sem = sd / math.sqrt(len(commute))
    dsw = DescrStatsW(commute)

    t_intervals = {}
    for conf in (0.9, 0.95, 0.99):
        low_s, high_s = stats.t.interval(conf, df=len(commute) - 1, loc=mean, scale=sem)
        low_sm, high_sm = dsw.tconfint_mean(alpha=1 - conf)
        assert math.isclose(low_s, low_sm, rel_tol=1e-12, abs_tol=1e-12)
        assert math.isclose(high_s, high_sm, rel_tol=1e-12, abs_tol=1e-12)
        t_intervals[str(conf)] = {"low": float(low_s), "high": float(high_s)}

    n_trials, k_wins = 100, 64
    wald_low, wald_high = proportion_confint(k_wins, n_trials, alpha=0.05, method="normal")
    wilson_low, wilson_high = proportion_confint(k_wins, n_trials, alpha=0.05, method="wilson")
    return {
        "sample": [float(v) for v in commute],
        "mean": mean,
        "sd": sd,
        "sem": sem,
        "tIntervals": t_intervals,
        "proportion": {
            "n": n_trials,
            "k": k_wins,
            "alpha": 0.05,
            "wald": [float(wald_low), float(wald_high)],
            "wilson": [float(wilson_low), float(wilson_high)],
        },
    }


def _hypothesis_tests(np, stats, sm_weightstats, multipletests) -> dict:
    # 1. One-sample z-test (known sigma = 10, mu0 = 50, x_bar = 54, n = 25, alpha = 0.05)
    mu0, sigma, x_bar, n, alpha = 50.0, 10.0, 54.0, 25, 0.05
    se = sigma / math.sqrt(n)
    z_stat = (x_bar - mu0) / se
    p_z = float(2 * stats.norm.sf(abs(z_stat)))
    z_crit = float(stats.norm.ppf(1 - alpha / 2))
    shift = abs(x_bar - mu0) / se
    power_z = float(stats.norm.sf(z_crit - shift) + stats.norm.cdf(-z_crit - shift))

    # 2. One-sample t-test on commute sample vs 16
    commute = np.array([12.0, 14.0, 15.0, 16.0, 18.0, 18.0, 22.0, 25.0, 31.0])
    t_one = stats.ttest_1samp(commute, popmean=16.0)

    # 3. Welch two-sample t-test: cross-check SciPy vs statsmodels
    a = np.array([18.0, 21.0, 19.0, 24.0, 20.0, 22.0])
    b = np.array([14.0, 17.0, 15.0, 16.0, 18.0, 15.0])
    t_welch = stats.ttest_ind(a, b, equal_var=False)
    t_sm, p_sm, df_sm = sm_weightstats.ttest_ind(a, b, usevar="unequal")
    assert math.isclose(t_welch.statistic, t_sm, rel_tol=1e-12, abs_tol=1e-12)
    assert math.isclose(t_welch.pvalue, p_sm, rel_tol=1e-12, abs_tol=1e-12)
    assert math.isclose(t_welch.df, df_sm, rel_tol=1e-12, abs_tol=1e-12)

    # 4. Mann-Whitney U (asymptotic without continuity for clean closed form, plus exact/default note)
    mw = stats.mannwhitneyu(a, b, method="asymptotic", use_continuity=False)

    # 5. Chi-square 2x2 contingency without Yates correction
    table = np.array([[28, 12], [16, 24]])
    chi2_res = stats.chi2_contingency(table, correction=False)

    # 6. Benjamini-Hochberg FDR: cross-check SciPy vs statsmodels
    pvals = [0.001, 0.008, 0.015, 0.042, 0.049, 0.12, 0.45, 0.81]
    bh_scipy = stats.false_discovery_control(pvals, method="bh")
    reject_sm, bh_sm, _, _ = multipletests(pvals, alpha=0.05, method="fdr_bh")
    assert all(math.isclose(x, y, rel_tol=1e-12, abs_tol=1e-12) for x, y in zip(bh_scipy, bh_sm))

    return {
        "zTest": {
            "mu0": mu0,
            "sigma": sigma,
            "xBar": x_bar,
            "n": n,
            "alpha": alpha,
            "z": z_stat,
            "pValue": p_z,
            "power": power_z,
        },
        "tOneSample": {
            "values": [float(v) for v in commute],
            "mu0": 16.0,
            "t": float(t_one.statistic),
            "df": float(t_one.df),
            "pValue": float(t_one.pvalue),
        },
        "welchTwoSample": {
            "a": [float(v) for v in a],
            "b": [float(v) for v in b],
            "t": float(t_welch.statistic),
            "df": float(t_welch.df),
            "pValue": float(t_welch.pvalue),
        },
        "mannWhitney": {
            "a": [float(v) for v in a],
            "b": [float(v) for v in b],
            "u": float(mw.statistic),
            "pValue": float(mw.pvalue),
        },
        "chiSquare2x2": {
            "table": table.tolist(),
            "chi2": float(chi2_res.statistic),
            "df": int(chi2_res.dof),
            "pValue": float(chi2_res.pvalue),
        },
        "benjaminiHochberg": {
            "pValues": pvals,
            "alpha": 0.05,
            "adjusted": floats(bh_scipy),
            "rejected": [bool(r) for r in reject_sm],
        },
    }


def _regression_table(np, sm) -> dict:
    hours = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0])
    scores = np.array([52.0, 57.0, 63.0, 68.0, 72.0, 79.0, 82.0, 91.0])
    design = sm.add_constant(hours)
    fit = sm.OLS(scores, design).fit()
    ci = fit.conf_int(alpha=0.05)
    return {
        "x": [float(v) for v in hours],
        "y": [float(v) for v in scores],
        "intercept": float(fit.params[0]),
        "slope": float(fit.params[1]),
        "seIntercept": float(fit.bse[0]),
        "seSlope": float(fit.bse[1]),
        "tIntercept": float(fit.tvalues[0]),
        "tSlope": float(fit.tvalues[1]),
        "pIntercept": float(fit.pvalues[0]),
        "pSlope": float(fit.pvalues[1]),
        "ciIntercept": [float(ci[0][0]), float(ci[0][1])],
        "ciSlope": [float(ci[1][0]), float(ci[1][1])],
        "rSquared": float(fit.rsquared),
        "adjRSquared": float(fit.rsquared_adj),
        "fStat": float(fit.fvalue),
        "fPValue": float(fit.f_pvalue),
        "dfModel": float(fit.df_model),
        "dfResid": float(fit.df_resid),
        "sigmaHat": float(math.sqrt(fit.mse_resid)),
        "rss": float(fit.ssr),
        "tss": float(fit.centered_tss),
    }


def _bootstrap_permutation(np, stats) -> dict:
    group_a = np.array([24.0, 28.0, 22.0, 31.0, 27.0, 25.0])
    group_b = np.array([19.0, 21.0, 17.0, 22.0, 20.0, 18.0])
    observed_diff = float(np.mean(group_a) - np.mean(group_b))

    def diff_means(x, y, axis=-1):
        return np.mean(x, axis=axis) - np.mean(y, axis=axis)

    perm = stats.permutation_test(
        (group_a, group_b),
        diff_means,
        permutation_type="independent",
        alternative="two-sided",
        n_resamples=math.inf,
    )
    se_a = float(np.std(group_a, ddof=1) / math.sqrt(len(group_a)))
    return {
        "groupA": [float(v) for v in group_a],
        "groupB": [float(v) for v in group_b],
        "observedDiff": observed_diff,
        "exactPermutationCount": math.comb(len(group_a) + len(group_b), len(group_a)),
        "exactPermutationP": float(perm.pvalue),
        "meanA": float(np.mean(group_a)),
        "seA": se_a,
    }


def inference() -> dict:
    import numpy as np
    from scipy import stats
    import statsmodels.api as sm
    from statsmodels.stats.multitest import multipletests
    from statsmodels.stats.proportion import proportion_confint
    from statsmodels.stats import weightstats as sm_weightstats

    return {
        "quantiles": _quantiles(stats),
        "studentT": _student_t(stats),
        "chiSquare": _chi_square(stats),
        "fDist": _f_dist(stats),
        "mle": _mle(np, stats),
        "confidenceIntervals": _confidence_intervals(np, stats, sm_weightstats.DescrStatsW, proportion_confint),
        "hypothesisTests": _hypothesis_tests(np, stats, sm_weightstats, multipletests),
        "regressionTable": _regression_table(np, sm),
        "bootstrapPermutation": _bootstrap_permutation(np, stats),
    }
