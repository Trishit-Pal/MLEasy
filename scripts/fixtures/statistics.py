"""Reference numbers for the lessons "Describing data" and "Random variables and expected value" from NumPy,
SciPy and pandas.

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


def statistics():
    return {
        "commute": _one_list(COMMUTE),
        "withFarAway": _one_list(COMMUTE + [FAR_AWAY]),
        "edgeCases": [_one_list(values) for values in EDGE_CASES],
        "students": _pair(HOURS, SCORES),
        "shapes": {name: _pair(SHAPE_HOURS, ys) for name, ys in SHAPES.items()},
        "edgePairs": [_pair([2, 2, 2], [10, 20, 30]), _pair([1, 2, 3], [5, 5, 5]), _pair([1, 4], [9, 3])],
        "randomVariables": random_variables(),
    }
