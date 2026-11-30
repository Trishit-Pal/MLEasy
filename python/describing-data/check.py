"""The from-scratch numbers must match NumPy, SciPy and pandas, and the lists must be the ones the playgrounds use."""
import json
import math
from pathlib import Path

FIXTURE = Path(__file__).resolve().parents[2] / "tests" / "fixtures" / "statistics.json"


def close(a, b, tol=1e-9):
    return math.isclose(float(a), float(b), rel_tol=tol, abs_tol=tol)


def same_lists_as_the_playgrounds(ours: dict) -> None:
    fixture = json.loads(FIXTURE.read_text(encoding="utf-8"))
    assert ours["minutes"].tolist() == fixture["commute"]["values"], "the 9 travel times differ from the playground"
    assert ours["far"].tolist() == fixture["withFarAway"]["values"], "the far-away point differs from the playground"
    assert ours["hours"].tolist() == fixture["students"]["xs"] and ours["score"].tolist() == fixture["students"]["ys"]
    assert close(ours["skewness"], fixture["commute"]["skewness"]) and close(ours["r"], fixture["students"]["correlation"])


def check(results: dict) -> None:
    import numpy as np
    from scipy import stats

    ours, lib = results["scratch"], results["library"]
    same_lists_as_the_playgrounds(ours)
    minutes = lib["minutes"]
    assert close(ours["mean"], minutes.mean()) and close(ours["median"], minutes.median())
    assert ours["modes"].tolist() == minutes.mode().tolist()
    # pandas .var() / .std() divide by n - 1; np.var / np.std divide by n
    assert close(ours["var_n1"], minutes.var()) and close(ours["s"], minutes.std())
    assert close(ours["var_n"], np.var(minutes)) and close(ours["sigma"], np.std(minutes))
    # straight-line interpolation, as np.percentile (method "linear") and pandas .quantile()
    for q, value in ((0.25, ours["q1"]), (0.75, ours["q3"]), (0.9, ours["p90"])):
        assert close(value, minutes.quantile(q)) and close(value, np.percentile(minutes, 100 * q))
    assert close(ours["far_q3"], np.percentile(ours["far"], 75)) and close(ours["far_q1"], np.percentile(ours["far"], 25))
    # the skewness divides by n, as scipy.stats.skew; pandas .skew() corrects for small samples and gives more
    assert close(ours["skewness"], lib["skewness"]) and close(ours["skewness"], stats.skew(ours["minutes"]))
    assert minutes.skew() > lib["skewness"] and close(minutes.skew(), stats.skew(minutes, bias=False))
    assert close(ours["skew"](ours["mirrored"]), stats.skew(ours["mirrored"])) and close(ours["skew"](ours["balanced"]), 0)
    # covariance divides by n - 1, as np.cov and pandas .cov(); the correlation as pandas .corr()
    students = lib["students"]
    assert close(ours["cov"], students.cov().loc["hours", "score"]) and close(ours["cov"], np.cov(ours["hours"], ours["score"])[0, 1])
    assert close(ours["r"], students.corr().loc["hours", "score"]) and close(ours["r"], stats.pearsonr(ours["hours"], ours["score"])[0])
    # the far-away point: the z-score with the spread that divides by n - 1, as pandas .std()
    far = lib["pd"].Series(ours["far"])
    assert close(ours["far_z"][-1], (60 - far.mean()) / far.std())
