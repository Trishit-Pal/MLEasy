"""Hand-made average, spread and bell curve must match NumPy and SciPy; simulated shares must be near the exact chances."""
import math


def check(results: dict) -> None:
    ours, theirs = results["scratch"], results["library"]
    assert ours["mean"] == theirs["mean"] == 5.0, "average differs"
    assert math.isclose(ours["spread"], theirs["spread"]) and ours["spread"] == 2.0, "spread differs"
    assert math.isclose(ours["height_170"], theirs["height_170"], rel_tol=1e-12), "bell curve height differs from SciPy"
    # 100,000 random values give the exact chance to within about half a percentage point
    assert abs(ours["within_one"] - theirs["within_one"]) < 0.005, "simulated 1-spread share is far from the exact chance"
    assert abs(ours["within_two"] - theirs["within_two"]) < 0.005, "simulated 2-spread share is far from the exact chance"
    assert math.isclose(ours["chance_spam_given_free"], 24 / 31), "conditional chance is wrong"
