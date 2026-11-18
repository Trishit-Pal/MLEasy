"""The hand-written scalers and one-hot encoder must give the same numbers as scikit-learn's."""
import numpy as np

TOLERANCE = 1e-12


def check(results: dict) -> None:
    ours, theirs = results["scratch"], results["library"]
    for name in ("age_minmax", "salary_minmax", "age_standard", "salary_standard"):
        assert np.allclose(ours[name], theirs[name], atol=TOLERANCE), f"{name} differs from scikit-learn"
    assert np.array_equal(ours["one_hot"], theirs["one_hot"]), "one-hot encoding differs from scikit-learn"
    assert list(ours["names"]) == list(theirs["encoder"].categories_[0]), "one-hot column order differs"
