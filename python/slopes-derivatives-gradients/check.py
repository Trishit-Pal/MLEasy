"""Slopes found with tiny steps must agree with the exact slopes that PyTorch works out."""
import numpy as np

TOLERANCE = 1e-5   # tiny-step slopes are very close to exact, but not exact


# numbers of the math section
def math_section_numbers(results: dict) -> None:
    def square(x):
        return x ** 2

    # 1. the slope of a line through (1, 3) and (4, 9)
    assert 9 - 3 == 6 and 4 - 1 == 3 and 6 / 3 == 2
    # 2. the table for y = x^2 at x = 1: (h, second x, its y, rise, slope)
    rows = [(1, 2, 4, 3, 3), (0.5, 1.5, 2.25, 1.25, 2.5), (0.1, 1.1, 1.21, 0.21, 2.1), (0.01, 1.01, 1.0201, 0.0201, 2.01)]
    for h, x2, y2, rise, slope in rows:
        assert round(1 + h, 10) == x2 and round(square(1 + h), 10) == y2
        assert round(square(1 + h) - 1, 10) == rise and round((square(1 + h) - 1) / h, 10) == slope
    # 3. the derivative: one row of the table, and the smallest step of scratch.py at x = 3
    assert round(square(1.1), 10) == 1.21 and round(1.21 - 1, 10) == 0.21 and round(0.21 / 0.1, 10) == 2.1
    assert round(results["scratch"]["slope"], 4) == 6.001
    # 4. the power rule and the sum rule
    assert 3 * 2 ** 2 == 3 * 4 == 12 and 2 * 3 == 6
    assert round(2.01 ** 3, 10) == 8.120601 and round(2.01 ** 3 - 8, 10) == 0.120601
    assert round((2.01 ** 3 - 8) / 0.01, 4) == 12.0601
    assert 2 * 3 + 1 == 7
    # 5. the chain rule for y = (3x + 1)^2 at x = 1
    u = 3 * 1 + 1
    assert u == 4 and 2 * u == 8 and 8 * 3 == 24
    assert 18 * 1 + 6 == 24 and all(9 * x ** 2 + 6 * x + 1 == (3 * x + 1) ** 2 for x in range(-5, 6))
    assert round(3 * 1.001 + 1, 10) == 4.003 and round(4.003 ** 2, 10) == 16.024009
    assert round(4.003 ** 2 - 16, 10) == 0.024009 and round((4.003 ** 2 - 16) / 0.001, 4) == 24.009
    # 7. the gradient of w1^2 + 3 w2^2 at (1, 2) and one step against it
    assert (2 * 1, 6 * 2) == (2, 12) and 1 ** 2 + 3 * 2 ** 2 == 13 == round(results["scratch"]["height"](results["scratch"]["w"]), 10)
    assert (round(1 - 0.1 * 2, 10), round(2 - 0.1 * 12, 10)) == (0.8, 0.8)
    assert round(0.8 ** 2, 10) == 0.64 and round(3 * 0.8 ** 2, 10) == 1.92 and round(0.64 + 1.92, 10) == 2.56
    assert round(results["scratch"]["height"](results["scratch"]["new_w"]), 6) == 2.56   # scratch.py used tiny-step slopes
    # 8. a second step from (0.8, 0.8) with the step size 0.1
    grad = (2 * 0.8, 6 * 0.8)
    assert (round(grad[0], 10), round(grad[1], 10)) == (1.6, 4.8)
    assert (round(0.1 * 1.6, 10), round(0.1 * 4.8, 10)) == (0.16, 0.48)
    new = (round(0.8 - 0.16, 10), round(0.8 - 0.48, 10))
    assert new == (0.64, 0.32)
    assert round(0.64 ** 2, 10) == 0.4096 and round(0.32 ** 2, 10) == 0.1024 and round(3 * 0.1024, 10) == 0.3072
    assert round(0.4096 + 0.3072, 10) == 0.7168 and round(0.7168, 2) == 0.72
    assert round(results["scratch"]["height"](np.array(new)), 10) == 0.7168


def check(results: dict) -> None:
    math_section_numbers(results)
    scratch, library = results["scratch"], results["library"]
    assert abs(scratch["slope_at_3"] - library["slope_at_3"]) < TOLERANCE, "slope of x^2 at 3 differs from PyTorch"
    assert abs(library["slope_at_3"] - 6.0) < 1e-12, "PyTorch should give exactly 6"
    assert np.allclose(scratch["grad"], library["grad"].numpy(), atol=TOLERANCE), "gradient differs from PyTorch"
    assert np.allclose(library["grad"].numpy(), [2.0, 12.0], atol=1e-12), "PyTorch should give exactly (2, 12)"
