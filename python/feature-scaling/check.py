"""The hand-written scalers and one-hot encoder must give the same numbers as scikit-learn's."""
import math

import numpy as np
from sklearn.preprocessing import MinMaxScaler, StandardScaler

TOLERANCE = 1e-12


# numbers of the math section
def math_section_numbers(results: dict) -> None:
    # 1. min-max scaling of the ages 20, 30, 60
    ages = np.array([[20.0], [30.0], [60.0]])
    assert 60 - 20 == 40 and [(a - 20) / 40 for a in (20, 30, 60)] == [0, 0.25, 1]
    assert np.allclose(MinMaxScaler().fit_transform(ages).ravel(), [0, 0.25, 1], atol=TOLERANCE)
    # all values the same: scikit-learn gives 0 for every value instead of dividing by zero
    same = np.array([[7.0], [7.0], [7.0]])
    assert np.array_equal(MinMaxScaler().fit_transform(same).ravel(), [0, 0, 0])
    # 2. standard scaling of 2, 4, 6 (the spread divides by n, as np.std and StandardScaler do)
    values = np.array([2.0, 4.0, 6.0])
    assert (2 + 4 + 6) / 3 == 4 and [v - 4 for v in (2, 4, 6)] == [-2, 0, 2] and [4, 0, 4] == [(v - 4) ** 2 for v in (2, 4, 6)]
    assert round(8 / 3, 2) == 2.67 and round(math.sqrt(8 / 3), 3) == 1.633 == round(float(np.std(values)), 3)
    scaler = StandardScaler().fit(values.reshape(-1, 1))
    assert round(float(scaler.scale_[0]), 3) == 1.633                                    # StandardScaler divides by n too
    assert [round(float(z), 2) for z in scaler.transform(values.reshape(-1, 1)).ravel()] == [-1.22, 0, 1.22]
    assert round(-2 / 1.633, 2) == -1.22 and round(-2 / 1.63, 2) == -1.23                # why the text divides by 1.633
    assert (-2) ** 2 * 3 / 8 == 1.5 and (1.5 + 0 + 1.5) / 3 == 1 and math.sqrt(1) == 1
    assert round(float(np.std(scaler.transform(values.reshape(-1, 1)))), 10) == 1
    # all values the same: the spread is 0, and StandardScaler divides by 1 instead, so every value becomes 0
    constant = StandardScaler().fit(same)
    assert constant.scale_[0] == 1 and np.array_equal(constant.transform(same).ravel(), [0, 0, 0])
    # 3. the gradient for one person: age 40, salary 50,000, error 100, n = 1
    assert 2 * 100 * 40 == 8_000 and 2 * 100 * 50_000 == 10_000_000 and 10_000_000 / 8_000 == 1_250
    # 4. distances between A (25, 30,000), B (55, 31,000) and C (26, 40,000)
    assert 55 - 25 == 30 and 31_000 - 30_000 == 1_000 and 30 ** 2 == 900 and 1_000 ** 2 == 1_000_000
    assert 900 + 1_000_000 == 1_000_900 and round(math.sqrt(1_000_900), 1) == 1000.4 == round(math.hypot(30, 1000), 1)
    assert 26 - 25 == 1 and 40_000 - 30_000 == 10_000 and 1 + 10_000 ** 2 == 100_000_001
    assert round(math.sqrt(100_000_001), 1) == 10_000
    assert round(math.sqrt(1_000_900) - 1000, 1) == 0.4 and round(10_000 / 1000.4) == 10
    # 5. one-hot encoding of the five cities of the code, and the distance between two cities
    assert list(results["scratch"]["names"]) == ["Delhi", "Goa", "Pune"]
    assert results["scratch"]["one_hot"].tolist() == [[0, 0, 1], [1, 0, 0], [0, 1, 0], [1, 0, 0], [0, 0, 1]]
    assert [0 - 1, 0 - 0, 1 - 0] == [-1, 0, 1] and [(-1) ** 2, 0 ** 2, 1 ** 2] == [1, 0, 1] and 1 + 0 + 1 == 2
    assert (0 - 1) ** 2 + (0 - 0) ** 2 + (1 - 0) ** 2 == 2 and round(math.sqrt(2), 2) == 1.41


def check(results: dict) -> None:
    math_section_numbers(results)
    ours, theirs = results["scratch"], results["library"]
    for name in ("age_minmax", "salary_minmax", "age_standard", "salary_standard"):
        assert np.allclose(ours[name], theirs[name], atol=TOLERANCE), f"{name} differs from scikit-learn"
    assert np.array_equal(ours["one_hot"], theirs["one_hot"]), "one-hot encoding differs from scikit-learn"
    assert list(ours["names"]) == list(theirs["encoder"].categories_[0]), "one-hot column order differs"
