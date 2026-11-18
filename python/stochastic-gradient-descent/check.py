"""Random batches never give the exact answer, but both versions must end close to it."""

CLOSE_ENOUGH = 1.0   # the exact slope is about 11.4 and the exact intercept about 34.3


def check(results: dict) -> None:
    scratch, library = results["scratch"], results["library"]
    exact = library["exact"]
    w_exact, b_exact = exact.coef_[0], exact.intercept_

    assert abs(scratch["w"] - w_exact) < CLOSE_ENOUGH, f"from-scratch slope {scratch['w']} is far from {w_exact}"
    assert abs(scratch["b"] - b_exact) < CLOSE_ENOUGH, f"from-scratch intercept {scratch['b']} is far from {b_exact}"

    model = library["model"]
    assert abs(model.coef_[0] - w_exact) < CLOSE_ENOUGH, "SGDRegressor slope is far from the exact answer"
    assert abs(model.intercept_[0] - b_exact) < CLOSE_ENOUGH, "SGDRegressor intercept is far from the exact answer"
