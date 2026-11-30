"""The from-scratch ridge and lasso must agree with scikit-learn, and with the numbers the browser graph is tested against."""
import json
from pathlib import Path

import numpy as np
from sklearn.linear_model import ElasticNet, Lasso, Ridge

FIXTURE = Path(__file__).resolve().parents[2] / "tests" / "fixtures" / "regularized.json"


# numbers of the math section
def math_section_numbers(results: dict) -> None:
    # 1. the penalty of the weights 3 and -4
    assert 3 ** 2 + (-4) ** 2 == 9 + 16 == 25 and abs(3) + abs(-4) == 7
    assert round(0.1 * 25, 10) == 2.5 and round(0.1 * 7, 10) == 0.7

    # 2., 3. and 4. one point with input 1 and answer 2, one weight w = 1.5, alpha = 0.3 (and r = 0.5)
    w, alpha, r = 1.5, 0.3, 0.5
    assert (w - 2) ** 2 == 0.25 and round(alpha * w ** 2, 10) == 0.675 and round(0.25 + 0.675, 10) == 0.925
    assert 0.5 * (w - 2) ** 2 == 0.125 and round(alpha * abs(w), 10) == 0.45 and round(0.125 + 0.45, 10) == 0.575
    assert round(alpha * r * abs(w), 10) == 0.225 and round(alpha * (1 - r) / 2 * w ** 2, 5) == 0.16875
    elastic = 0.5 * (w - 2) ** 2 + alpha * r * abs(w) + alpha * (1 - r) / 2 * w ** 2
    assert round(elastic, 3) == 0.519 == round(0.125 + 0.225 + 0.169, 3)
    assert round(alpha * (1 - r) / 2, 10) == 0.075 and w ** 2 == 2.25 and round(0.075 * 2.25, 3) == 0.169

    # 5. the extra slope 2 * alpha * w, checked with a tiny step at the weights 3 and -4
    def penalty(weights):
        return 0.1 * np.sum(np.array(weights) ** 2)
    h = 1e-6
    slopes = [(penalty([3 + h, -4]) - penalty([3 - h, -4])) / (2 * h), (penalty([3, -4 + h]) - penalty([3, -4 - h])) / (2 * h)]
    assert [round(s, 6) for s in slopes] == [0.6, -0.8] == [round(2 * 0.1 * 3, 10), round(2 * 0.1 * -4, 10)]

    # 6. one weight: ridge divides by 1 + alpha, lasso is the soft threshold
    soft = results["scratch"]["soft_threshold"]
    assert round(2 / 1.3, 2) == 1.54 and round(2 - 0.3, 10) == 1.7 == round(soft(2, 0.3), 10)
    assert soft(0.6, 0.6) == 0 and round(soft(-0.6, 0.3), 10) == round(-0.6 + 0.3, 10) == -0.3
    table = {0: (2, 0.6, 2, 0.6), 0.3: (1.54, 0.46, 1.7, 0.3), 0.6: (1.25, 0.375, 1.4, 0), 1: (1, 0.3, 1, 0)}
    for a, row in table.items():
        assert abs(2 / (1 + a) - row[0]) < 0.005 and abs(0.6 / (1 + a) - row[1]) < 0.005   # as rounded in the table
        assert round(soft(2, a), 10) == row[2] and round(soft(0.6, a), 10) == row[3]
    assert (round(2 / 1.3, 2), round(0.6 / 1.3, 2)) == (1.54, 0.46)
    # the three cases, by trying many weights: the lowest point of 1/2 (w - c)^2 + alpha |w|
    grid = np.round(np.arange(-3, 3.0001, 0.0001), 4)
    for c, a in ((2, 0.3), (0.6, 0.6), (0.2, 0.6), (-0.6, 0.6), (-0.6, 0.3), (-2, 0.3)):
        lowest = grid[np.argmin(0.5 * (grid - c) ** 2 + a * np.abs(grid))]
        assert abs(lowest - soft(c, a)) < 1e-9, (c, a, lowest)
        lowest_ridge = grid[np.argmin((grid - c) ** 2 + a * grid ** 2)]
        assert abs(lowest_ridge - c / (1 + a)) < 1e-4
    # scikit-learn, fitted to the one point, gives the same numbers: Ridge has no 1/n, Lasso and ElasticNet have 1/(2n)
    for a in (0.3, 0.6, 1.0):
        assert abs(Ridge(alpha=a, fit_intercept=False).fit([[1.0]], [2.0]).coef_[0] - 2 / (1 + a)) < 1e-12
        assert abs(Lasso(alpha=a, fit_intercept=False).fit([[1.0]], [2.0]).coef_[0] - soft(2, a)) < 1e-12
        assert abs(Lasso(alpha=a, fit_intercept=False).fit([[1.0]], [0.6]).coef_[0] - soft(0.6, a)) < 1e-12
        net = ElasticNet(alpha=a, l1_ratio=0.5, fit_intercept=False).fit([[1.0]], [2.0]).coef_[0]
        assert abs(net - (2 - a * 0.5) / (1 + a * 0.5)) < 1e-12
    assert Lasso(alpha=0.3, fit_intercept=False).fit([[1.0]], [-0.6]).coef_[0] == soft(-0.6, 0.3)
    # in scratch.py, pull is this c: every scaled column has an average square of 1
    Z = results["scratch"]["Z"]
    assert np.allclose(np.mean(Z ** 2, axis=0), 1)


def check(results: dict) -> None:
    math_section_numbers(results)
    scratch, library = results["scratch"], results["library"]

    def weights_of(name):
        return library["models"][name][-1].coef_

    # ridge has one exact answer: the two versions must be equal
    for name in ("ridge, alpha 0.01", "ridge, alpha 100"):
        assert np.allclose(scratch["models"][name], weights_of(name), atol=1e-6), f"{name}: weights differ"

    # lasso is found step by step: equal within half a percent of the largest weight, and the same weights are 0
    for name in ("lasso, alpha 0.1", "lasso, alpha 1"):
        ours, theirs = scratch["models"][name], weights_of(name)
        assert np.max(np.abs(ours - theirs)) < 0.005 * np.max(np.abs(theirs)), f"{name}: weights differ"
        assert np.array_equal(ours == 0, theirs == 0), f"{name}: different weights are 0"

    # the browser graph is tested against this file, so all three agree
    fixture = json.loads(FIXTURE.read_text(encoding="utf-8"))
    assert np.allclose(scratch["models"]["ridge, alpha 0.01"], fixture["ridge"]["0.01"]["weights"], atol=1e-6)
    assert np.allclose(scratch["models"]["lasso, alpha 1"], fixture["lasso"]["1.0"]["weights"], atol=1e-3)

    # the point of the lesson: a little penalty helps on new data, far too much hurts
    loss = scratch["loss"]
    x_test, y_test = scratch["x_test"], scratch["y_test"]
    plain, good, strong = (loss(scratch["models"][name], x_test, y_test) for name in ("no penalty", "ridge, alpha 0.01", "ridge, alpha 100"))
    assert good < plain / 10, "a small ridge penalty should cut the test loss a lot"
    assert strong > good, "a very strong penalty should be worse than a small one"
