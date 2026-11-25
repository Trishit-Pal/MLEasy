"""The loop and the NumPy version of the same sum must agree, and a seed must repeat its numbers.
The numbers in the section "The rules, one at a time" must calculate right."""
import numpy as np


# numbers of the math section
def math_section_numbers(results: dict) -> None:
    a, b = np.array([1, 4, 2]), np.array([2, 1, 5])
    # 1. position by position
    assert (a + b).tolist() == [3, 5, 7]
    # 2. one number for every position
    assert (a * 2).tolist() == [2, 8, 4]
    # 3. the dot product: first a * b, then the sum
    assert (a * b).tolist() == [2, 4, 10]
    assert (a * b).sum() == a @ b == 16
    # 4. the mean of the array a from array_maths.py
    long_a = results["array_maths"]["a"]
    assert long_a.tolist() == [1, 4, 2, 6, 3]
    assert long_a.sum() == 16 and long_a.size == 5
    assert 16 / 5 == long_a.mean() == 3.2
    assert round(5 * 3.2, 10) == 16


def check(results: dict) -> None:
    math_section_numbers(results)
    maths = results["array_maths"]
    assert maths["loop_result"] == maths["numpy_result"] == [3, 5, 7, 8, 7], "loop and NumPy give different sums"
    assert maths["a"] @ maths["b"] == 40, "dot product is wrong"

    first = np.random.default_rng(0).random(3)
    second = np.random.default_rng(0).random(3)
    assert np.array_equal(first, second), "the same seed did not give the same numbers"

    picking = results["shapes_and_picking"]
    assert picking["X"].shape == (3, 2), "the table should have 3 rows and 2 columns"
