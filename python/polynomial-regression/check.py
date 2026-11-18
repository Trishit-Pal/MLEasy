"""The from-scratch curve and the scikit-learn pipeline must be the same curve."""
import numpy as np


def check(results: dict) -> None:
    scratch, library = results["scratch"], results["library"]
    assert np.array_equal(scratch["speed"], library["speed"]), "the two snippets use different data"

    for degree in (1, 2, 3):
        line = library["models"][degree].named_steps["linearregression"]
        from_library = np.concatenate([[line.intercept_], line.coef_])
        assert np.allclose(scratch["models"][degree], from_library, rtol=1e-6, atol=1e-8), f"degree {degree}: coefficients differ"

    new = np.array([80.0, 130.0])
    for degree in (1, 2, 3):
        ours = scratch["predict"](scratch["models"][degree], new)
        theirs = library["models"][degree].predict(new.reshape(-1, 1))
        assert np.allclose(ours, theirs, rtol=1e-6), f"degree {degree}: predictions differ"

    # a curve fits these points better than a straight line
    losses = [scratch["mean_squared_error"](scratch["predict"](scratch["models"][d], scratch["speed"]), scratch["distance"]) for d in (1, 2, 3)]
    assert losses[0] > 2 * losses[1], "the degree 2 curve should fit much better than the line"
    assert losses[1] >= losses[2], "a higher degree can never fit the training points worse"
