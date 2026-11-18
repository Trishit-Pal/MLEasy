"""The from-scratch ridge and lasso must agree with scikit-learn, and with the numbers the browser graph is tested against."""
import json
from pathlib import Path

import numpy as np

FIXTURE = Path(__file__).resolve().parents[2] / "tests" / "fixtures" / "regularized.json"


def check(results: dict) -> None:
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
