"""The from-scratch numbers must match scipy.stats and the playground fixtures, and assert every math-section number."""
import json
import math
from pathlib import Path

FIXTURE = Path(__file__).resolve().parents[2] / "tests" / "fixtures" / "statistics.json"


def close(a, b, tol=1e-12):
    return math.isclose(float(a), float(b), rel_tol=tol, abs_tol=tol)


def same_as_playgrounds(ours: dict) -> None:
    fixture = json.loads(FIXTURE.read_text(encoding="utf-8"))["randomVariables"]
    half = fixture["dice"]["halfLoaded"]
    assert ours["loaded_p"].tolist() == half["chances"]
    assert close(ours["loaded_mean"], half["mean"]) and close(ours["loaded_var"], half["variance"])
    assert all(close(a, b) for a, b in zip(ours["loaded_cdf"], half["cdf"]))

    fam = fixture["joints"]["families"]
    assert ours["counts"].tolist() == fam["counts"]
    assert all(close(a, b) for a, b in zip(ours["px"], fam["marginals"]["x"]))
    assert all(close(a, b) for a, b in zip(ours["py"], fam["marginals"]["y"]))
    assert all(close(a, b) for a, b in zip(ours["given_x1"], fam["conditional"][0]))
    assert all(close(a, b) for a, b in zip(ours["given_x2"], fam["conditional"][1]))
    assert close(ours["cond_mean_x1"], fam["conditionalMean"][0])
    assert close(ours["cond_mean_x2"], fam["conditionalMean"][1])
    assert close(ours["cov_xy"], fam["covariance"]) and close(ours["rho_xy"], fam["correlation"])
    assert ours["is_independent"] is fam["independent"]

    zc = fixture["joints"]["zeroCovariance"]
    assert ours["zero_cov_counts"].tolist() == zc["counts"]
    assert close(ours["zc_cov"], zc["covariance"]) and ours["zc_independent"] is zc["independent"]


# numbers of the math section
def math_section_numbers(results: dict) -> None:
    import numpy as np

    ours, lib = results["scratch"], results["library"]
    die = lib["die"]
    faces = ours["faces"]
    # 1. PMF of the half-loaded die
    assert [round(x, 4) for x in ours["loaded_p"]] == [round(1 / 12, 4)] + [round(2 / 12, 4)] * 4 + [round(3 / 12, 4)]
    assert close(ours["loaded_p"].sum(), 1) and round(1 / 12, 4) == 0.0833 and round(2 / 12, 4) == 0.1667
    assert round(3 / 12, 2) == 0.25 and (1 + 2 + 2 + 2 + 2 + 3) / 12 == 1
    # 2. CDF of the fair and half-loaded die
    assert close(ours["fair_cdf"][2], 0.5) and close(ours["fair_cdf"][5], 1)
    assert round(ours["loaded_cdf"][0], 4) == 0.0833 and round(ours["loaded_cdf"][1], 2) == 0.25
    assert round(ours["loaded_cdf"][2], 4) == round(5 / 12, 4) == 0.4167
    assert round(ours["loaded_cdf"][3], 4) == round(7 / 12, 4) == 0.5833
    assert round(ours["loaded_cdf"][4], 2) == 0.75 and close(ours["loaded_cdf"][5], 1)
    # 3. Expected value E[X]
    assert round(ours["fair_mean"], 1) == 3.5 and (1 + 2 + 3 + 4 + 5 + 6) / 6 == 3.5
    assert (1 * 1 + 2 * 2 + 3 * 2 + 4 * 2 + 5 * 2 + 6 * 3) == 47
    assert close(ours["loaded_mean"], 47 / 12) and round(ours["loaded_mean"], 4) == 3.9167 and round(die.mean(), 4) == 3.9167
    # 4. Variance and shortcut E[X^2] - (E[X])^2
    assert (1 * 1 + 4 * 2 + 9 * 2 + 16 * 2 + 25 * 2 + 36 * 3) == 217
    assert close(ours["loaded_ex2"], 217 / 12) and round(ours["loaded_ex2"], 4) == 18.0833
    assert round(ours["loaded_mean"] ** 2, 4) == round((47 / 12) ** 2, 4) == 15.3403
    assert close(ours["loaded_var"], 395 / 144) and round(ours["loaded_var"], 4) == 2.7431 and round(die.var(), 4) == 2.7431
    assert round(ours["loaded_sigma"], 4) == 1.6562 and round(die.std(), 4) == 1.6562
    assert close(ours["fair_var"], 35 / 12) and round(ours["fair_var"], 2) == 2.92
    assert (6.25 + 2.25 + 0.25 + 0.25 + 2.25 + 6.25) == 17.5 and close(17.5 / 6, ours["fair_var"])
    assert round(ours["fair_var"], 4) == 2.9167 and round(math.sqrt(ours["fair_var"]), 4) == 1.7078
    # 5. Shifting and scaling Y = 2X + 3
    assert close(ours["y_mean"], 2 * ours["loaded_mean"] + 3) and round(ours["y_mean"], 4) == 10.8333
    assert close(ours["y_var"], 4 * ours["loaded_var"]) and round(ours["y_var"], 4) == 10.9722
    assert round(math.sqrt(ours["y_var"]), 4) == round(2 * ours["loaded_sigma"], 4) == 3.3124
    # 6. Flat continuous density and area
    assert round(ours["wait_height"], 1) == 0.1 and round(ours["wait_area"], 1) == 0.3
    assert round(ours["narrow_height"], 1) == 2.0 and round(ours["narrow_area"], 1) == 0.6
    # 7. Joint, marginal and conditional from the 20 families
    assert ours["counts"].sum() == 20
    assert [round(x, 2) for x in ours["joint"].ravel()] == [0.15, 0.30, 0.05, 0.05, 0.20, 0.25]
    assert [round(x, 2) for x in ours["px"]] == [0.50, 0.50] and [round(x, 2) for x in ours["py"]] == [0.20, 0.50, 0.30]
    assert [round(x, 2) for x in ours["given_x1"]] == [0.30, 0.60, 0.10]
    assert [round(x, 2) for x in ours["given_x2"]] == [0.10, 0.40, 0.50]
    # 8. Independence
    assert close(ours["px"][0] * ours["py"][0], 0.10) and close(ours["joint"][0, 0], 0.15)
    assert ours["is_independent"] is False
    assert close(ours["zc_px"][0] * ours["zc_py"][0], 0.125) and close(ours["zc_joint"][0, 0], 0.05)
    # 9. Covariance and correlation of X and Y
    assert close(ours["mx"], 1.5) and close(ours["my"], 1.1)
    assert close(ours["var_x"], 0.25) and close(math.sqrt(ours["var_x"]), 0.5)
    assert close(ours["var_y"], 0.49) and close(math.sqrt(ours["var_y"]), 0.7)
    assert close(ours["exy"], 1.80) and close(ours["cov_xy"], 0.15)
    assert close(ours["rho_xy"], 0.15 / 0.35) and round(ours["rho_xy"], 4) == 0.4286
    assert close(ours["zc_cov"], 0.0) and ours["zc_independent"] is False
    # 10. Sum of two random variables Var(X + Y)
    assert close(ours["var_sum"], ours["var_x"] + ours["var_y"] + 2 * ours["cov_xy"])
    assert close(ours["var_sum"], 1.04) and close(ours["var_x"] + ours["var_y"], 0.74)
    # 11. Conditional expectation
    assert close(ours["cond_mean_x1"], 0.8) and close(ours["cond_mean_x2"], 1.4)
    assert close(ours["px"][0] * ours["cond_mean_x1"] + ours["px"][1] * ours["cond_mean_x2"], ours["my"])
    # Quiz and library output checks
    assert close(np.sum((faces - ours["loaded_mean"]) ** 2 * ours["loaded_p"]), die.var())


def check(results: dict) -> None:
    import numpy as np

    ours, lib = results["scratch"], results["library"]
    same_as_playgrounds(ours)
    math_section_numbers(results)
    die = lib["die"]
    assert close(ours["loaded_mean"], die.mean())
    assert close(ours["loaded_var"], die.var())
    assert close(ours["loaded_sigma"], die.std())
    assert all(close(a, b) for a, b in zip(ours["loaded_p"], die.pmf(ours["faces"])))
    assert all(close(a, b) for a, b in zip(ours["loaded_cdf"], die.cdf(ours["faces"])))
    assert abs(lib["throws"].mean() - die.mean()) < 0.2
    assert close(ours["wait_height"], lib["wait"].pdf(3))
    assert close(ours["wait_area"], lib["wait"].cdf(5) - lib["wait"].cdf(2))
    assert close(ours["narrow_height"], lib["narrow"].pdf(0.25))
    assert close(ours["narrow_area"], lib["narrow"].cdf(0.4) - lib["narrow"].cdf(0.1))
    assert close(np.dot(ours["y_faces"], ours["loaded_p"]), 2 * die.mean() + 3)
