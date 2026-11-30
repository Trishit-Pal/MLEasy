"""Checks that the from-scratch code, scikit-learn and the browser graph all agree."""
import json
from pathlib import Path

import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error

TOLERANCE = 1e-3
FIXTURE = Path(__file__).resolve().parents[2] / "tests" / "fixtures" / "linear-regression.json"


# numbers of the math section
def math_section_numbers(results: dict) -> None:
    model = results["library"]["model"]
    # 1. the line of the code, for a student who studied 3 hours
    assert (round(model.coef_[0], 3), round(model.intercept_, 3)) == (7.979, 11.166)
    assert round(model.coef_[0] * 3 + model.intercept_, 1) == 35.1 and round(7.979 * 3 + 11.166, 1) == 35.1
    assert round(model.predict([[3]])[0], 1) == 35.1
    # 2. and 3. three points and the line y = 1 * x + 1
    x = np.array([1.0, 2.0, 3.0])
    y = np.array([3.0, 5.0, 6.0])
    error = 1 * x + 1 - y
    assert list(1 * x + 1) == [2, 3, 4] and list(error) == [-1, -2, -2] and list(error ** 2) == [1, 4, 4]
    assert np.sum(error ** 2) == 9 and np.sum(error ** 2) / 3 == 3
    assert mean_squared_error(y, 1 * x + 1) == 3          # scikit-learn divides by n too
    # 4. the two gradients
    assert np.sum(error * x) == -11 and round(2 / 3 * -11, 2) == -7.33
    assert np.sum(error) == -5 and round(2 / 3 * -5, 2) == -3.33
    def loss(w, b):
        return np.mean((w * x + b - y) ** 2)
    h = 1e-6
    assert round((loss(1, 1 + h) - loss(1, 1 - h)) / (2 * h), 2) == -3.33   # the slope for b, with a tiny step
    # 5. one step with alpha = 0.1, and the loss of the new line
    w_new, b_new = 1 - 0.1 * (2 / 3 * -11), 1 - 0.1 * (2 / 3 * -5)
    assert (round(w_new, 3), round(b_new, 3)) == (1.733, 1.333)
    assert round(1 - 0.1 * -7.33, 3) == 1.733 and round(1 - 0.1 * -3.33, 3) == 1.333
    new = w_new * x + b_new
    assert [round(v, 3) for v in new] == [3.067, 4.8, 6.533]
    assert [round(v, 3) for v in new - y] == [0.067, -0.2, 0.533]
    assert [round(v, 3) for v in (new - y) ** 2] == [0.004, 0.04, 0.284]
    assert round(loss(w_new, b_new), 2) == 0.11 and round((0.004 + 0.040 + 0.284) / 3, 2) == 0.11
    # 6. the exact answer with means, for the same three points
    x_mean, y_mean = x.mean(), y.mean()
    assert x_mean == 2 and round(y_mean, 3) == 4.667
    assert list(x - x_mean) == [-1, 0, 1] and [round(v, 3) for v in y - y_mean] == [-1.667, 0.333, 1.333]
    products = (x - x_mean) * (y - y_mean)
    assert [round(v, 3) + 0 for v in products] == [1.667, 0, 1.333] and round(np.sum(products), 10) == 3
    assert np.sum((x - x_mean) ** 2) == 2 and round(np.sum(products) / 2, 10) == 1.5
    assert round((-1) * (-1.667) + 0 * 0.333 + 1 * 1.333, 10) == 3 and (-1) ** 2 + 0 ** 2 + 1 ** 2 == 2
    assert round(y_mean - 1.5 * x_mean, 3) == 1.667 and round(4.667 - 1.5 * 2, 3) == 1.667
    exact = LinearRegression().fit(x.reshape(-1, 1), y)
    assert round(exact.coef_[0], 10) == 1.5 and round(exact.intercept_, 3) == 1.667
    assert round(loss(1.5, y_mean - 1.5 * x_mean), 3) == 0.056       # the best loss of step 5
    # the formula with means gives scikit-learn's answer for the 30 students as well
    hours, score = results["library"]["hours"], results["library"]["score"]
    gaps = hours - hours.mean()
    w30 = np.sum(gaps * (score - score.mean())) / np.sum(gaps ** 2)
    assert abs(w30 - model.coef_[0]) < 1e-9 and abs(score.mean() - w30 * hours.mean() - model.intercept_) < 1e-9
    # when every x is the same: no single best line, and scikit-learn returns w = 0 and b = the mean of y
    same = np.array([[2.0], [2.0], [2.0]])
    flat = LinearRegression().fit(same, y)
    assert flat.coef_[0] == 0 and abs(flat.intercept_ - y_mean) < 1e-12
    assert np.isclose(np.mean((1 * same[:, 0] + (y_mean - 2) - y) ** 2), np.mean((5 * same[:, 0] + (y_mean - 10) - y) ** 2))


def check(results: dict) -> None:
    """`results` maps each snippet's file name to the variables it left behind."""
    math_section_numbers(results)
    scratch, library = results["scratch"], results["library"]
    model = library["model"]
    assert abs(scratch["w"] - model.coef_[0]) < TOLERANCE, "from-scratch slope differs from scikit-learn"
    assert abs(scratch["b"] - model.intercept_) < TOLERANCE, "from-scratch intercept differs from scikit-learn"

    # the browser graph is tested against this same file, so all three agree
    exact = json.loads(FIXTURE.read_text(encoding="utf-8"))["exact"]
    assert abs(scratch["w"] - exact["w"]) < TOLERANCE, "slope differs from the reference used by the graph"
    assert abs(scratch["b"] - exact["b"]) < TOLERANCE, "intercept differs from the reference used by the graph"
