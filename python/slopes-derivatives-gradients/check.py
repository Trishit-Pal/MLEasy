"""Slopes found with tiny steps must agree with the exact slopes that PyTorch works out."""
import numpy as np

TOLERANCE = 1e-5   # tiny-step slopes are very close to exact, but not exact


def check(results: dict) -> None:
    scratch, library = results["scratch"], results["library"]
    assert abs(scratch["slope_at_3"] - library["slope_at_3"]) < TOLERANCE, "slope of x^2 at 3 differs from PyTorch"
    assert abs(library["slope_at_3"] - 6.0) < 1e-12, "PyTorch should give exactly 6"
    assert np.allclose(scratch["grad"], library["grad"].numpy(), atol=TOLERANCE), "gradient differs from PyTorch"
    assert np.allclose(library["grad"].numpy(), [2.0, 12.0], atol=1e-12), "PyTorch should give exactly (2, 12)"
