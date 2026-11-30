"""The by-hand perceptron must use the data of the graph and behave as the lesson says."""
import json
from pathlib import Path

import warnings

import numpy as np
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import Perceptron

ROOT = Path(__file__).resolve().parents[2]


# numbers of the math section
def math_section_numbers(results: dict) -> None:
    scratch = results["scratch"]
    perceptron, small, small_answers = scratch["perceptron"], scratch["small"], scratch["small_answers"]

    def total(w, b, x):
        return float(np.dot(w, x) + b)

    def step(z):
        return 1 if z >= 0 else 0                                   # the step of the page and of scratch.py

    # 1. the neuron with the weights (1, 1) and the bias -1
    w, b = np.array([1.0, 1.0]), -1.0
    assert total(w, b, [1, 2]) == 1 * 1 + 1 * 2 - 1 == 2 and step(2) == 1
    assert total(w, b, [-2, 1]) == -2 + 1 - 1 == -2 and step(-2) == 0
    # 1. a sum of exactly 0: the page's code says 1, scikit-learn's predict says 0 (it uses "sum > 0")
    _, _, mistakes = perceptron(np.array([[1.0, 1.0], [5.0, 5.0]]), np.array([1, 1]))
    assert mistakes == [0], "at z = 0 the code of the page must answer 1"
    library_model = Perceptron(shuffle=False).fit(small, small_answers)
    library_model.coef_, library_model.intercept_ = np.zeros((1, 2)), np.zeros(1)
    assert library_model.decision_function([[1.0, 1.0]])[0] == 0 and library_model.predict([[1.0, 1.0]])[0] == 0

    # 2. the wrong point (-1, -1) of the run, worked through: error -1, new weights (1, 1), bias -1, new sum -3
    x, y = np.array([-1.0, -1.0]), 0
    w, b = np.zeros(2), 0.0
    output = step(total(w, b, x))
    assert total(w, b, x) == 0 and output == 1 and y - output == -1
    w, b = w + (y - output) * x, b + (y - output)
    assert w.tolist() == [1.0, 1.0] and b == -1.0
    assert total(w, b, x) == 1 * (-1) + 1 * (-1) - 1 == -3 and step(-3) == 0
    assert total(w, b, x) == 0 - ((-1) ** 2 + (-1) ** 2 + 1)            # step 4: smaller by the same amount

    # 3. the four points: sums of the second pass; scikit-learn with these settings counts z = 0 as a mistake
    assert [total(w, b, p) for p in small] == [2, -3, 2, -2]
    library_model = Perceptron(shuffle=False).fit(small, small_answers)     # the one setting the match needs
    assert library_model.coef_[0].tolist() == [2.0, 1.0] and library_model.intercept_.tolist() == [1.0]
    assert library_model.score(small, small_answers) == 1.0
    defaults = Perceptron().fit(small, small_answers)                # the defaults shuffle and end elsewhere
    assert defaults.shuffle is True and defaults.eta0 == 1.0
    assert defaults.coef_[0].tolist() != [2.0, 1.0]
    # scikit-learn also changes after a sum of 0 when the answer is 0 (as -1 inside): the same step as the page's rule
    with warnings.catch_warnings():                                # one pass is stopped on purpose
        warnings.simplefilter("ignore", ConvergenceWarning)
        first_zero = Perceptron(shuffle=False, max_iter=1).fit([[-1.0, -1.0], [2.0, 1.0]], [0, 1])
    assert first_zero.coef_[0].tolist() == [1.0, 1.0] and first_zero.intercept_.tolist() == [-1.0]

    # 4. why the update helps: weights (1, 1), bias -1, the point (0.2, 0.3) with the answer 1
    w, b, x = np.array([1.0, 1.0]), -1.0, np.array([0.2, 0.3])
    z_old = total(w, b, x)
    assert round(z_old, 2) == round(0.2 + 0.3 - 1, 2) == -0.5 and step(z_old) == 0
    w_new, b_new = w + x, b + 1
    assert np.allclose(w_new, [1.2, 1.3]) and b_new == 0
    z_new = total(w_new, b_new, x)
    assert round(1.2 * 0.2, 2) == 0.24 and round(1.3 * 0.3, 2) == 0.39 and round(z_new, 2) == round(0.24 + 0.39, 2) == 0.63
    assert round(z_old + 0.2 ** 2 + 0.3 ** 2 + 1, 2) == round(-0.5 + 0.04 + 0.09 + 1, 2) == 0.63 and step(z_new) == 1

    # 5. a learning rate of 0.5 from weights of 0: everything is half as big, and the line is the same
    def with_rate(rate):
        w, b = np.zeros(2), 0.0
        for _ in range(30):
            wrong = 0
            for x, y in zip(small, small_answers):
                error = y - step(total(w, b, x))
                w, b, wrong = w + rate * error * x, b + rate * error, wrong + (error != 0)
            if wrong == 0:
                return w, b
    w_half, b_half = with_rate(0.5)
    assert w_half.tolist() == [0.5, 0.5] and b_half == -0.5
    w_one, _, _ = perceptron(small, small_answers)
    assert np.allclose(w_half, 0.5 * w_one)


def check(results: dict) -> None:
    math_section_numbers(results)
    scratch, library = results["scratch"], results["library"]

    # the snippets make the "blobs" data of the graph themselves
    saved = json.loads((ROOT / "src" / "data" / "datasets" / "classes.json").read_text(encoding="utf-8"))["blobs"]["points"]
    for snippet in (scratch, library):
        assert np.allclose(snippet["points"], [[p["x"], p["y"]] for p in saved]), "not the blobs data of the graph"
        assert snippet["group"].tolist() == [p["label"] for p in saved]

    # the example by hand: one mistake in the first pass (the second point), none in the second
    weights, bias, mistakes = scratch["perceptron"](scratch["small"], scratch["small_answers"])
    assert weights.tolist() == [1.0, 1.0] and bias == -1.0 and mistakes == [1, 0]

    # the playground's run: 25, 4 and 0 mistakes, and a line that separates the groups
    assert scratch["mistakes"] == [25, 4, 0], "the mistakes per pass differ from the playground"
    assert np.array_equal(scratch["outputs"], scratch["group"])

    # the four corners never settle
    assert len(scratch["corner_mistakes"]) == 30 and min(scratch["corner_mistakes"]) > 0
    assert library["stuck"].score(library["corners"], library["corner_answers"]) < 1

    # scikit-learn's perceptron also separates the two groups
    assert library["model"].score(library["points"], library["group"]) == 1.0
