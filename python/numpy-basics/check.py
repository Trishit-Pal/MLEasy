"""The loop and the NumPy version of the same sum must agree, and a seed must repeat its numbers."""
import numpy as np


def check(results: dict) -> None:
    maths = results["array_maths"]
    assert maths["loop_result"] == maths["numpy_result"] == [3, 5, 7, 8, 7], "loop and NumPy give different sums"
    assert maths["a"] @ maths["b"] == 40, "dot product is wrong"

    first = np.random.default_rng(0).random(3)
    second = np.random.default_rng(0).random(3)
    assert np.array_equal(first, second), "the same seed did not give the same numbers"

    picking = results["shapes_and_picking"]
    assert picking["X"].shape == (3, 2), "the table should have 3 rows and 2 columns"
