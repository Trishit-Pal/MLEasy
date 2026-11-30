"""The from-scratch linear SVM, scikit-learn and the browser graph must find the same border."""
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]


# numbers of the math section
def math_section_numbers(results: dict) -> None:
    library = results["library"]
    model = library["linear_models"][1]
    w, b = model.coef_[0], model.intercept_[0]
    norm = np.linalg.norm(w)
    # 1. the decision value at (6, 6), with the weights of the code (C = 1)
    assert (round(w[0], 2), round(w[1], 3), round(b, 3)) == (1.08, 0.991, -10.169)
    assert round(1.08 * 6, 2) == 6.48 and round(0.991 * 6, 3) == 5.946 and round(6.48 + 5.946 - 10.169, 3) == 2.257
    assert round(6.48 + 5.946 - 10.169, 2) == 2.26 == round(model.decision_function([[6, 6]])[0], 2)
    # 2. one step of length 1 along w changes f by the length of w; the width of the street
    step = w / norm
    assert np.isclose(model.decision_function([[6 + step[0], 6 + step[1]]])[0] - model.decision_function([[6, 6]])[0], norm)
    assert round(1.08 ** 2 + 0.991 ** 2, 3) == 2.148 and round(np.sqrt(2.148), 3) == 1.466 == round(norm, 3)
    assert round(2 / 1.466, 2) == 1.36 == round(2 / norm, 2)
    # 3. the rule: y f(x) for the point (6, 6) of group +1, and for f(x) = -0.5 of group -1
    assert round(1 * 2.26, 2) == 2.26 >= 1 and (-1) * (-0.5) == 0.5
    # 4. the hinge loss in its three cases, and the table
    hinge = lambda margin: max(0, 1 - margin)
    assert round(1 - 2.26, 2) == -1.26 and hinge(2.26) == 0 and hinge(0.5) == 0.5 and 1 - (-1) == 2 == hinge(-1)
    assert [hinge(v) for v in (2, 1, 0.5, 0, -1)] == [0, 0, 0.5, 1, 2]
    # 5. what training makes small, for the model of step 2 with C = 1
    side = np.where(library["group"] == 1, 1, -1)
    costs = np.maximum(0, 1 - side * model.decision_function(library["points"]))
    assert round(0.5 * 2.148, 3) == 1.074 == round(0.5 * (w @ w), 3) and round(costs.sum(), 3) == 8.818
    assert round(1.074 + 1 * 8.818, 3) == 9.892 == round(0.5 * (w @ w) + costs.sum(), 3)
    # 6. the RBF kernel: the table, one worked number, and a vote of two support vectors
    cells = [(0.5, 0.1, "0.975"), (0.5, 1, "0.779"), (0.5, 10, "0.082"), (1, 0.1, "0.905"), (1, 1, "0.368"),
             (1, 10, "0.00005"), (2, 0.1, "0.670"), (2, 1, "0.018")]
    for d, g, typed in cells:
        assert round(np.exp(-g * d ** 2), len(typed) - 2) == float(typed), (d, g, typed)
    assert np.exp(-10 * 0 ** 2) == 1 and round(np.exp(-10 * 2 ** 2), 10) == 0          # the row d = 0, and "almost 0"
    assert 1 * 0.5 ** 2 == 0.25 and round(np.exp(-0.25), 3) == 0.779
    assert round(1 * 1 * 0.779 + 1 * (-1) * 0.368 + 0, 3) == 0.411
    assert round(np.exp(-0.25) - np.exp(-1), 3) == 0.411


def check(results: dict) -> None:
    math_section_numbers(results)
    scratch, library = results["scratch"], results["library"]
    datasets = json.loads((ROOT / "src" / "data" / "datasets" / "classes.json").read_text(encoding="utf-8"))

    # the snippets use the "overlap" and the "circles" datasets of the graph
    assert np.allclose(scratch["points"], [[p["x"], p["y"]] for p in datasets["overlap"]["points"]]), "not the graph's data"
    assert np.allclose(library["ring_points"], [[p["x"], p["y"]] for p in datasets["circles"]["points"]]), "not the graph's ring data"
    assert list(library["ring_group"]) == [p["label"] for p in datasets["circles"]["points"]], "not the graph's ring groups"

    # the from-scratch border is scikit-learn's border
    model = library["linear_models"][1]
    assert np.allclose(scratch["w"], model.coef_[0], atol=0.02), "from-scratch w differs from scikit-learn"
    assert abs(scratch["b"] - model.intercept_[0]) < 0.1, "from-scratch b differs from scikit-learn"
    assert np.mean(scratch["guesses"] == model.predict(scratch["points"])) >= 0.97, "the two models sort points differently"
    street = 2 / np.linalg.norm(model.coef_[0])
    assert abs(scratch["street"] - street) / street < 0.1, "the width of the street differs by more than 10%"
    assert scratch["near"] == model.n_support_.sum(), "the number of support vectors differs"

    # and both are the reference that the graph is tested against
    cases = json.loads((ROOT / "tests" / "fixtures" / "classification.json").read_text(encoding="utf-8"))["svm"]["cases"]
    reference = next(c for c in cases if c["dataset"] == "overlap" and c["kernel"] == "linear" and c["C"] == 1.0)
    assert np.allclose(model.coef_[0], reference["w"], atol=1e-2), "w differs from the reference used by the graph"
    assert model.n_support_.sum() == reference["supportVectors"], "support vector count differs from the reference"

    # the point of the second part: a straight border fails on the ring, a curved one solves it
    assert library["straight"].score(library["ring_points"], library["ring_group"]) < 0.7
    assert library["rbf_models"][1].score(library["ring_points"], library["ring_group"]) == 1.0
