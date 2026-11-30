"""The from-scratch curve and the scikit-learn pipeline must be the same curve."""
import numpy as np
from sklearn.preprocessing import PolynomialFeatures


# numbers of the math section
def math_section_numbers(results: dict) -> None:
    scratch = results["scratch"]
    b, w1, w2 = scratch["models"][2]
    assert (round(b, 5), round(w1, 5), round(w2, 5)) == (2.99621, 0.21418, 0.00584)
    # 1. the curve at a speed of 70, with the three numbers as the playground shows them
    assert round(0.214 * 70, 2) == 14.98 and round(0.0058 * 70 ** 2, 2) == 28.42 and round(3 + 14.98 + 28.42, 2) == 46.4
    assert round(scratch["predict"](scratch["models"][2], np.array([70.0]))[0], 1) == 46.6
    # 2. the new columns: the table, and the first car of the code
    assert [x ** 2 for x in (20, 50, 100)] == [400, 2500, 10000]
    assert scratch["speed"][0] == 63.8 and round(63.8 * 63.8, 2) == 4070.44
    assert np.allclose(scratch["make_features"](scratch["speed"][:1], 2)[0], [1, 63.8, 4070.44])
    # 3. the curve of degree 2 through (0, 1), (1, 2) and (2, 5)
    x = np.array([0.0, 1.0, 2.0])
    y = np.array([1.0, 2.0, 5.0])
    assert np.allclose(np.linalg.solve(scratch["make_features"](x, 2), y), [1, 0, 1])
    assert 2 * 0 + 4 * 1 - (2 * 0 + 2 * 1) == 4 - 2 == 2 and 1 - 1 == 0
    assert list(1 + x ** 2) == [1, 2, 5]
    # 4. the loss of the curve and of the line y = 1 + 2x on the same three points
    assert scratch["mean_squared_error"](1 + x ** 2, y) == 0
    assert list(1 + 2 * x) == [1, 3, 5] and list(1 + 2 * x - y) == [0, 1, 0]
    assert round(scratch["mean_squared_error"](1 + 2 * x, y), 3) == round(1 / 3, 3) == 0.333
    # 5. numbers to learn for one input, and columns for two and for ten inputs
    for degree in (1, 2, 3):
        assert len(scratch["models"][degree]) == degree + 1
    # the count leaves out the column of ones: scratch.py adds it, PolynomialFeatures does with its default
    assert scratch["make_features"](scratch["speed"][:1], 2).shape[1] == 3 == 2 + 1
    assert PolynomialFeatures(2).fit(np.zeros((1, 1))).n_output_features_ == 3
    assert PolynomialFeatures(2, include_bias=False).fit(np.zeros((1, 1))).n_output_features_ == 2
    two_inputs = PolynomialFeatures(2, include_bias=False).fit(np.zeros((1, 2)))
    assert 2 + 3 == 5 == two_inputs.n_output_features_
    assert list(two_inputs.get_feature_names_out(["x1", "x2"])) == ["x1", "x2", "x1^2", "x1 x2", "x2^2"]
    for degree in range(1, 6):
        count = PolynomialFeatures(degree, include_bias=False).fit(np.zeros((1, 2))).n_output_features_
        assert count == sum(k + 1 for k in range(1, degree + 1))
    assert PolynomialFeatures(3, include_bias=False).fit(np.zeros((1, 10))).n_output_features_ == 285


def check(results: dict) -> None:
    math_section_numbers(results)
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
