"""Reference numbers for the lessons "Describing data", "Random variables and expected value" and
"Bernoulli, binomial, geometric and Poisson" from NumPy, SciPy, pandas and the math module.

The three libraries are first checked against each other here; the fixture keeps one value of each.
A value that is not defined (NumPy and SciPy give nan) is written as null.
Every setting a value depends on is written in the call, also where it is the default.
The fences and the outliers are plain arithmetic on the library quartiles (q1 - 1.5 iqr, q3 + 1.5 iqr): no
library has the 1.5 x IQR rule, so they agree with src/ml/describe.ts only because both use the same formula.
"""
import math

# The lists of the lesson: minutes to get to school for 9 students, and the far-away point of the playground.
COMMUTE = [12, 14, 15, 16, 18, 18, 22, 25, 31]
FAR_AWAY = 60
# Hours studied and exam score of 5 students.
HOURS = [1, 2, 3, 4, 5]
SCORES = [50, 70, 80, 70, 80]
# The ready-made shapes of the second playground: hours 1 to 9 and a score for each.
SHAPE_HOURS = [1, 2, 3, 4, 5, 6, 7, 8, 9]
SHAPES = {
    "rising": [30, 36, 45, 50, 58, 62, 72, 76, 86],
    "falling": [88, 80, 75, 64, 60, 52, 45, 38, 30],
    "cloud": [55, 30, 70, 45, 62, 38, 52, 68, 35],
    "curve": [37, 58, 73, 82, 85, 82, 73, 58, 37],
}
# The edge cases of the first playground and of the unit tests: one value, all values equal, two values.
EDGE_CASES = [[5], [4, 4, 4], [3, 7]]

# "Random variables": a die whose load moves chance from the 1 to the 6 (0 = fair, 1 = a second 6 instead of the 1).
DIE_LOADS = {"fair": 0, "halfLoaded": 0.5, "trick": 1}
# 20 families: X = number of cars (rows), Y = number of children (columns).
CARS = [1, 2]
CHILDREN = [0, 1, 2]
JOINTS = {
    "families": [[3, 6, 1], [1, 4, 5]],
    # both rows have the same mean number of children, so the covariance is 0, but X and Y are not independent
    "zeroCovariance": [[1, 8, 1], [4, 2, 4]],
    # no family has 1 car: the chances given X = 1 are not defined
    "emptyRow": [[0, 0, 0], [2, 5, 3]],
    "allZero": [[0, 0, 0], [0, 0, 0]],
}


def _same(*numbers: float) -> float:
    """All libraries must give the same number (or all nan); returns it, or None for nan."""
    first = numbers[0]
    if all(math.isnan(n) for n in numbers):
        return None
    assert all(math.isclose(n, first, rel_tol=1e-12, abs_tol=1e-12) for n in numbers), numbers
    return float(first)


def _quiet(work):
    """Runs work() with NumPy's warnings about nan switched off (they are expected for the edge cases)."""
    import warnings

    import numpy as np

    with warnings.catch_warnings(), np.errstate(all="ignore"):
        warnings.simplefilter("ignore")
        return work()


def _one_list(values: list) -> dict:
    import numpy as np
    import pandas as pd
    from scipy import stats

    a = np.array(values, dtype=float)
    s = pd.Series(a)
    quart = {}
    for name, q in (("q1", 0.25), ("q2", 0.5), ("q3", 0.75), ("p90", 0.9)):
        # NumPy's default method is "linear"; pandas uses straight-line interpolation by default too
        quart[name] = _same(np.quantile(a, q, method="linear"), np.percentile(a, 100 * q), s.quantile(q))
    # scipy.stats.iqr with interpolation="linear" is the same straight-line rule
    iqr = _same(quart["q3"] - quart["q1"], stats.iqr(a, rng=(25, 75), interpolation="linear"))
    low, high = quart["q1"] - 1.5 * iqr, quart["q3"] + 1.5 * iqr
    return {
        "values": [float(v) for v in values],
        "mean": _same(np.mean(a), s.mean()),
        "median": _same(np.median(a), s.median(), quart["q2"]),
        "modes": [float(v) for v in s.mode()],
        **quart,
        "iqr": iqr,
        "range": float(a.max() - a.min()),
        "varianceN": _same(np.var(a, ddof=0), s.var(ddof=0)),
        "varianceN1": _quiet(lambda: _same(np.var(a, ddof=1), s.var(ddof=1))),
        "spreadN": _same(np.std(a, ddof=0), s.std(ddof=0)),
        "spreadN1": _quiet(lambda: _same(np.std(a, ddof=1), s.std(ddof=1))),
        # scipy.stats.skew with bias=True divides by n; pandas .skew() corrects for small samples, so it is not used
        "skewness": _quiet(lambda: _same(stats.skew(a, bias=True))),
        "fences": {"low": low, "high": high},
        "outliers": [float(v) for v in a if v < low or v > high],
    }


def _pair(xs: list, ys: list) -> dict:
    import numpy as np
    import pandas as pd
    from scipy import stats

    x, y = pd.Series(xs, dtype=float), pd.Series(ys, dtype=float)
    return {
        "xs": [float(v) for v in xs],
        "ys": [float(v) for v in ys],
        # np.cov and pandas .cov() with ddof=1 divide by n - 1
        "covariance": _same(np.cov(xs, ys, ddof=1)[0, 1], x.cov(y, ddof=1)),
        "correlation": _quiet(lambda: _same(np.corrcoef(xs, ys)[0, 1], x.corr(y), stats.pearsonr(xs, ys)[0])),
    }


def _discrete(values, chances) -> dict:
    """A PMF: its mean and variance from NumPy and from scipy.stats.rv_discrete, and its CDF (np.cumsum)."""
    import numpy as np
    from scipy import stats

    v, p = np.array(values, dtype=float), np.array(chances, dtype=float)
    mean = float(np.dot(v, p))
    variance = float(np.dot((v - mean) ** 2, p))
    rv = stats.rv_discrete(values=(v, p))
    return {
        "values": v.tolist(),
        "chances": p.tolist(),
        "mean": _same(mean, rv.mean()),
        "variance": _same(variance, rv.var()),
        "cdf": np.cumsum(p).tolist(),
    }


def _die(load: float) -> dict:
    chances = [(1 - load) / 6] + [1 / 6] * 4 + [(1 + load) / 6]
    return {"load": load, **_discrete(range(1, 7), chances)}


def _two_dice() -> dict:
    import numpy as np

    sums, counts = np.unique(np.add.outer(np.arange(1, 7), np.arange(1, 7)), return_counts=True)
    return _discrete(sums, counts / 36)


def _joint(counts: list) -> dict:
    """A table of counts read as the joint distribution of X (rows) and Y (columns). nan (an empty row or table) is null."""
    import numpy as np

    def nulls(a):
        return [None if math.isnan(v) else float(v) for v in a]

    def work():
        n = np.array(counts, dtype=float)
        x, y = np.array(CARS, dtype=float), np.array(CHILDREN, dtype=float)
        joint = n / n.sum()
        px, py = joint.sum(axis=1), joint.sum(axis=0)
        mx, my = float(x @ px), float(y @ py)
        cov = ((x - mx)[:, None] * (y - my)[None, :] * joint).sum()
        sx, sy = np.sqrt(((x - mx) ** 2) @ px), np.sqrt(((y - my) ** 2) @ py)  # NumPy floats: 0 / 0 gives nan
        given_x = joint / px[:, None]
        empty = n.sum() == 0
        return {
            "counts": n.tolist(),
            "xValues": x.tolist(),
            "yValues": y.tolist(),
            "marginals": None if empty else {"x": px.tolist(), "y": py.tolist()},
            "conditional": [None if math.isnan(row[0]) else row.tolist() for row in given_x],
            "conditionalMean": nulls(given_x @ y),
            "covariance": _same(cov, float(x @ joint @ y) - mx * my),
            "correlation": _same(cov / (sx * sy)),
            "independent": None if empty else bool(np.allclose(joint, np.outer(px, py), rtol=0, atol=1e-9)),
            "independentTable": None if empty else (np.outer(n.sum(axis=1), n.sum(axis=0)) / n.sum()).tolist(),
        }

    return _quiet(work)


def random_variables() -> dict:
    return {
        "dice": {**{name: _die(load) for name, load in DIE_LOADS.items()}, "twoDice": _two_dice()},
        "joints": {name: _joint(counts) for name, counts in JOINTS.items()},
    }


# "Discrete distributions": the settings of the playground, with both ends of every range.
# p runs 0 to 1 (geometric 0.01 to 1), n 1 to 100, the rate 0.1 to 30.
COUNTING = [(0, 0), (4, 4), (5, 0), (5, 2), (5, 3), (7, 3), (10, 3), (52, 5), (100, 50), (100, 100)]
LOG_GAMMA_AT = [0.1, 0.5, 1, 1.5, 2, 3.7, 5, 10.25, 31, 101, 171]
BARS_CUT_OFF = 1e-6  # the bars stop where the chance left over is below this
SETTINGS = [
    ("bernoulli", {"p": 0}),
    ("bernoulli", {"p": 0.3}),
    ("bernoulli", {"p": 1}),
    ("binomial", {"n": 1, "p": 0.5}),
    ("binomial", {"n": 10, "p": 0.3}),
    ("binomial", {"n": 100, "p": 0.03}),
    ("binomial", {"n": 100, "p": 0.5}),
    ("binomial", {"n": 100, "p": 0}),
    ("binomial", {"n": 100, "p": 1}),
    ("geometric", {"p": 0.01}),
    ("geometric", {"p": 0.3}),
    ("geometric", {"p": 1}),
    ("poisson", {"rate": 0.1}),
    ("poisson", {"rate": 3}),
    ("poisson", {"rate": 10}),
    ("poisson", {"rate": 30}),
]
SHOWN_BARS = 60  # the fixture keeps the first bars of a long distribution, and the last one


def _frozen(kind: str, numbers: dict):
    """The scipy.stats distribution of a setting. scipy.stats.geom counts the tries up to and including the first success."""
    from scipy import stats

    if kind == "bernoulli":
        return stats.bernoulli(numbers["p"]), 0
    if kind == "binomial":
        return stats.binom(numbers["n"], numbers["p"]), 0
    if kind == "geometric":
        return stats.geom(numbers["p"]), 1
    return stats.poisson(numbers["rate"]), 0


def _by_hand(kind: str, numbers: dict, k: int) -> float:
    """The same chance from the plain formulas with math.comb and math.exp: SciPy must agree with them."""
    if kind == "bernoulli":
        return {0: 1 - numbers["p"], 1: numbers["p"]}.get(k, 0)
    if kind == "binomial":
        n, p = numbers["n"], numbers["p"]
        return math.comb(n, k) * p**k * (1 - p) ** (n - k) if 0 <= k <= n else 0
    if kind == "geometric":
        return (1 - numbers["p"]) ** (k - 1) * numbers["p"] if k >= 1 else 0
    rate = numbers["rate"]
    return math.exp(-rate) * rate**k / math.factorial(k)


def _discrete_setting(kind: str, numbers: dict) -> dict:
    """pmf, cdf, mean and variance from scipy.stats at some k, and where the bars of the page stop (with the chance left over)."""
    dist, start = _frozen(kind, numbers)
    # the last bar: the first k whose upper tail P(X > k) is below BARS_CUT_OFF
    last = start
    while dist.sf(last) >= BARS_CUT_OFF:
        last += 1
    ks = sorted(set(range(start, min(last, start + SHOWN_BARS) + 1)) | {last})
    pmf = [float(dist.pmf(k)) for k in ks]
    for k, chance in zip(ks, pmf):
        assert math.isclose(chance, _by_hand(kind, numbers, k), rel_tol=1e-10, abs_tol=1e-13), (kind, numbers, k)
    mean, variance = float(dist.mean()), float(dist.var())
    formula_mean, formula_variance = {
        "bernoulli": lambda: (numbers["p"], numbers["p"] * (1 - numbers["p"])),
        "binomial": lambda: (numbers["n"] * numbers["p"], numbers["n"] * numbers["p"] * (1 - numbers["p"])),
        "geometric": lambda: (1 / numbers["p"], (1 - numbers["p"]) / numbers["p"] ** 2),
        "poisson": lambda: (numbers["rate"], numbers["rate"]),
    }[kind]()
    assert math.isclose(mean, formula_mean, rel_tol=1e-12, abs_tol=1e-12), (kind, numbers)
    assert math.isclose(variance, formula_variance, rel_tol=1e-12, abs_tol=1e-12), (kind, numbers)
    return {
        "kind": kind,
        **numbers,
        "ks": ks,
        "pmf": pmf,
        "cdf": [float(dist.cdf(k)) for k in ks],
        "mean": mean,
        "variance": variance,
        "lastK": last,
        "cutOff": float(dist.sf(last)),
    }


def discrete_distributions() -> dict:
    import numpy as np
    from scipy import special

    log_gamma = []
    for x in LOG_GAMMA_AT:
        # three sources: the math module, SciPy, and the logarithm of the factorial for whole numbers
        values = [math.lgamma(x), float(special.gammaln(x))]
        if float(x).is_integer():
            values.append(math.log(math.factorial(int(x) - 1)))
        log_gamma.append({"x": x, "value": _same(*values)})
    counting = [
        {"n": n, "k": k, "arrangements": float(math.perm(n, k)), "combinations": float(math.comb(n, k))}
        for n, k in COUNTING
    ]
    assert all(np.isclose(c["arrangements"], c["combinations"] * math.factorial(c["k"]), rtol=1e-12) for c in counting)
    return {
        "logGamma": log_gamma,
        "counting": counting,
        "settings": [_quiet(lambda: _discrete_setting(kind, numbers)) for kind, numbers in SETTINGS],  # SciPy warns about p = 1
    }


def continuous_distributions() -> dict:
    """Reference PDF, CDF, areas, means and variances for uniform, exponential, gamma and beta from scipy.stats."""
    import numpy as np
    from scipy import stats

    settings = [
        ("uniform", {"a": -5, "b": 5}, [-6, -5, 0, 5, 6], [(-5, 0), (-2, 3), (-6, 6)]),
        ("uniform", {"a": 0, "b": 1}, [-0.5, 0, 0.25, 1, 1.5], [(0, 0.4), (0.2, 0.8)]),
        ("uniform", {"a": 2, "b": 2.1}, [1.9, 2, 2.05, 2.1, 2.2], [(2, 2.05), (2.02, 2.08)]),
        ("uniform", {"a": 1, "b": 5}, [0, 1, 2.5, 5, 6], [(1.5, 3.5), (2, 4)]),
        ("exponential", {"rate": 0.2}, [-1, 0, 1, 5, 15], [(0, 5), (2, 10)]),
        ("exponential", {"rate": 1}, [-0.5, 0, 0.5, 1, 3], [(0, 1), (1, 4)]),
        ("exponential", {"rate": 3}, [-0.5, 0, 0.2, 1, 2.5], [(0, 0.5), (0.2, 1.2)]),
        ("gamma", {"shape": 1, "rate": 0.2}, [-1, 0, 1, 5, 15], [(0, 5), (2, 10)]),
        ("gamma", {"shape": 3, "rate": 1}, [-0.5, 0, 1, 2, 5, 8], [(0, 2), (1, 5)]),
        ("gamma", {"shape": 10, "rate": 3}, [-0.5, 0, 2, 3.3, 6], [(1, 4), (2, 5)]),
        ("beta", {"a": 1, "b": 1}, [-0.1, 0, 0.25, 0.5, 1, 1.1], [(0, 0.4), (0.2, 0.8)]),
        ("beta", {"a": 2, "b": 5}, [-0.1, 0, 0.2, 0.5, 0.8, 1, 1.1], [(0, 0.3), (0.1, 0.6)]),
        ("beta", {"a": 1, "b": 20}, [-0.1, 0, 0.05, 0.2, 1, 1.1], [(0, 0.1), (0.05, 0.25)]),
        ("beta", {"a": 20, "b": 1}, [-0.1, 0, 0.8, 0.95, 1, 1.1], [(0.75, 0.95), (0.9, 1)]),
        ("beta", {"a": 20, "b": 20}, [-0.1, 0, 0.3, 0.5, 0.7, 1, 1.1], [(0.3, 0.7), (0.4, 0.6)]),
    ]

    out = []
    for kind, numbers, xs, intervals in settings:
        if kind == "uniform":
            a, b = numbers["a"], numbers["b"]
            dist = stats.uniform(loc=a, scale=b - a)
            f_mean, f_var = (a + b) / 2, (b - a) ** 2 / 12
        elif kind == "exponential":
            rate = numbers["rate"]
            dist = stats.expon(scale=1 / rate)
            f_mean, f_var = 1 / rate, 1 / (rate**2)
        elif kind == "gamma":
            shape, rate = numbers["shape"], numbers["rate"]
            dist = stats.gamma(a=shape, scale=1 / rate)
            f_mean, f_var = shape / rate, shape / (rate**2)
        else:
            a, b = numbers["a"], numbers["b"]
            dist = stats.beta(a, b)
            f_mean, f_var = a / (a + b), (a * b) / (((a + b) ** 2) * (a + b + 1))

        mean, variance = float(dist.mean()), float(dist.var())
        assert math.isclose(mean, f_mean, rel_tol=1e-12, abs_tol=1e-12), (kind, numbers)
        assert math.isclose(variance, f_var, rel_tol=1e-12, abs_tol=1e-12), (kind, numbers)
        out.append({
            "kind": kind,
            **numbers,
            "xs": [float(x) for x in xs],
            "pdf": [float(dist.pdf(x)) for x in xs],
            "cdf": [float(dist.cdf(x)) for x in xs],
            "mean": mean,
            "variance": variance,
            "intervals": [{"low": float(lo), "high": float(hi), "area": float(dist.cdf(hi) - dist.cdf(lo))} for lo, hi in intervals],
        })
    return {"settings": out}


def sampling_populations() -> dict:
    """Reference estimates from 1,000,000 NumPy draws for the four populations in the CLT lesson."""
    import numpy as np

    rng = np.random.default_rng(12345)
    n = 1_000_000
    bump_pick = rng.random(n) < 0.5
    two_bumps = np.where(bump_pick, 2.0, 8.0) + rng.normal(0.0, 0.8, size=n)
    draws = {
        "skewed": rng.exponential(scale=1.0, size=n),
        "two-bumps": two_bumps,
        "die": rng.integers(1, 7, size=n).astype(float),
        "rare-yes": (rng.random(n) < 0.1).astype(float),
    }
    return {
        name: {"mean": float(arr.mean()), "spread": float(arr.std(ddof=0))}
        for name, arr in draws.items()
    }


def statistics():
    return {
        "commute": _one_list(COMMUTE),
        "withFarAway": _one_list(COMMUTE + [FAR_AWAY]),
        "edgeCases": [_one_list(values) for values in EDGE_CASES],
        "students": _pair(HOURS, SCORES),
        "shapes": {name: _pair(SHAPE_HOURS, ys) for name, ys in SHAPES.items()},
        "edgePairs": [_pair([2, 2, 2], [10, 20, 30]), _pair([1, 2, 3], [5, 5, 5]), _pair([1, 4], [9, 3])],
        "randomVariables": random_variables(),
        "discrete": discrete_distributions(),
        "continuous": continuous_distributions(),
        "sampling": sampling_populations(),
    }
