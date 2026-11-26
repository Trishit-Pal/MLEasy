"""Random batches never give the exact answer, but both versions must end close to it."""

import math

import numpy as np

CLOSE_ENOUGH = 1.0   # the exact slope is about 11.4 and the exact intercept about 34.3


# numbers of the math section
def math_section_numbers(results: dict) -> None:
    # 1. and 3. four students and the line y = 1 * x + 0
    x = np.array([1, 2, 3, 4])
    y = np.array([3, 3, 7, 7])
    error = 1 * x + 0 - y
    own = 2 * error * x
    assert list(error) == [-2, -1, -4, -3] and list(own) == [-4, -4, -24, -24]
    assert list(error * x) == [-2, -2, -12, -12] and sum(error * x) == -28 and 2 / 4 * -28 == -14
    assert own.mean() == -14 == (-4 - 4 - 24 - 24) / 4
    # the slope of the mean squared error for w, found with a tiny step, is the same -14
    def mse(w):
        return np.mean((w * x - y) ** 2)
    assert round((mse(1 + 1e-6) - mse(1 - 1e-6)) / 2e-6, 6) == -14
    # 2. and 3. batches of two students
    def batch_gradient(students):
        index = np.array(students) - 1
        return 2 / len(index) * np.sum(error[index] * x[index])
    assert (-4) * 3 + (-3) * 4 == -24 and 2 / 2 * -24 == -24 == batch_gradient([3, 4])
    assert batch_gradient([1, 2]) == (-4 - 4) / 2 == -4 and batch_gradient([2, 3]) == (-4 - 24) / 2 == -14
    # 5. updates in one epoch: n / B, rounded up
    assert 30 / 5 == 6 and len(range(0, 30, 5)) == 6 and 40 * 6 == 240 == results["scratch"]["updates"]
    assert 30 / 4 == 7.5 and math.ceil(30 / 4) == 8 == len(range(0, 30, 4))
    assert [len(range(30)[s:s + 4]) for s in range(0, 30, 4)] == [4] * 7 + [2]
    assert 1_000_000 / 100 == 10_000


def check(results: dict) -> None:
    math_section_numbers(results)
    scratch, library = results["scratch"], results["library"]
    exact = library["exact"]
    w_exact, b_exact = exact.coef_[0], exact.intercept_

    assert abs(scratch["w"] - w_exact) < CLOSE_ENOUGH, f"from-scratch slope {scratch['w']} is far from {w_exact}"
    assert abs(scratch["b"] - b_exact) < CLOSE_ENOUGH, f"from-scratch intercept {scratch['b']} is far from {b_exact}"

    model = library["model"]
    assert abs(model.coef_[0] - w_exact) < CLOSE_ENOUGH, "SGDRegressor slope is far from the exact answer"
    assert abs(model.intercept_[0] - b_exact) < CLOSE_ENOUGH, "SGDRegressor intercept is far from the exact answer"
