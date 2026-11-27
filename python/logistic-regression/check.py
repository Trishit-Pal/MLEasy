"""The from-scratch gradient descent, scikit-learn and the browser graph must find the same logistic models."""
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import log_loss

FIXTURE = Path(__file__).resolve().parents[2] / "tests" / "fixtures" / "classification.json"
DATASETS = Path(__file__).resolve().parents[2] / "src" / "data" / "datasets"


# numbers of the math section
def math_section_numbers(results: dict) -> None:
    scratch, library = results["scratch"], results["library"]
    sigmoid = scratch["sigmoid"]
    w, b = scratch["w_hours"], scratch["b_hours"]
    # 1. the score of a student with 6 hours, with the model of the code
    assert (round(w, 3), round(b, 3)) == (2.561, -11.405) and round(library["model"].coef_[0, 0], 3) == 2.560
    assert round(2.561 * 6, 3) == 15.366 and round(15.366 - 11.405, 2) == 3.96 == round(w * 6 + b, 2)
    # 2. the sigmoid: the table, z = 2, and the two facts
    assert [round(sigmoid(z), 3) for z in (-4, -2, 0, 2, 4)] == [0.018, 0.119, 0.5, 0.881, 0.982]
    assert round(np.exp(-2), 3) == 0.135 and round(1 / 1.135, 3) == 0.881 == round(sigmoid(2), 3)
    assert np.exp(0) == 1 and sigmoid(0) == 1 / (1 + 1) == 0.5
    assert all(abs(sigmoid(-z) - (1 - sigmoid(z))) < 1e-12 for z in np.linspace(-6, 6, 25))
    assert round(np.exp(2), 3) == 7.389 and round(1 + 7.389, 3) == 8.389 and round(1 / 8.389, 3) == 0.119
    assert round(sigmoid(-2), 3) == 0.119 and round(1 - 0.881, 3) == 0.119
    # 3. the border: p >= 0.5 exactly when z >= 0, and the border of the code at 4.45 hours
    assert all((sigmoid(z) >= 0.5) == (z >= 0) for z in np.linspace(-3, 3, 61))
    assert round(11.405 / 2.561, 2) == 4.45 == round(scratch["middle"], 2) == round(-b / w, 2)
    # 4. the log loss: the cost table, two students, scikit-learn, a chance of exactly 0, knowing nothing
    assert [round(-np.log(p), 3) for p in (0.99, 0.9, 0.5, 0.1, 0.01)] == [0.010, 0.105, 0.693, 2.303, 4.605]
    assert round(-np.log(0.9), 3) == 0.105 and round(1 - 0.2, 1) == 0.8 and round(-np.log(0.8), 3) == 0.223
    assert round((0.105 + 0.223) / 2, 3) == 0.164 == round(log_loss([1, 0], [0.9, 0.2]), 3)
    assert round((-np.log(0.9) - np.log(0.8)) / 2, 3) == 0.164                           # natural logarithm
    eps = np.finfo(float).eps
    assert round(eps, 16) == 0.0000000000000002 and round(-np.log(eps)) == 36
    assert round(log_loss([1], [0.0], labels=[0, 1])) == 36 == round(log_loss([0], [1.0], labels=[0, 1]))
    assert round(-np.log(0.5), 3) == 0.693 and round(scratch["log_loss"](np.full(24, 0.5)), 3) == 0.693
    # 5. the slope of the sigmoid at z = 2: the formula and a small step
    assert round(0.881 * 0.119, 3) == 0.105 == round(sigmoid(2) * (1 - sigmoid(2)), 3)
    assert round(sigmoid(2.001), 6) == 0.880902 and round(sigmoid(2), 6) == 0.880797
    assert round(0.880902 - 0.880797, 6) == 0.000105 and round(0.000105 / 0.001, 3) == 0.105
    assert round((sigmoid(2.001) - sigmoid(2)) / 0.001, 3) == 0.105
    assert round(0.5 * 0.5, 2) == 0.25
    # 6. the slopes of the two costs at p = 0.3, by a small step: ln(p) has 1 / p; 1 - p has -1; -ln(1 - p) has 1 / (1 - p)
    assert round((np.log(0.3001) - np.log(0.3)) / 0.0001, 2) == round(1 / 0.3, 2)
    assert round(((1 - 0.3001) - (1 - 0.3)) / 0.0001, 6) == -1
    assert round((-np.log(1 - 0.3001) + np.log(1 - 0.3)) / 0.0001, 2) == round(1 / (1 - 0.3), 2)
    # 6. the gradient, one step by hand: x = 1, y = 1, start at 0, learning rate 1
    assert sigmoid(0) == 0.5 and 0.5 - 1 == -0.5 and 0 - 1 * (-0.5 * 1) == 0.5 and 0 - 1 * (-0.5) == 0.5
    assert 0.5 * 1 + 0.5 == 1 and round(sigmoid(1), 3) == 0.731


def check(results: dict) -> None:
    math_section_numbers(results)
    scratch, library = results["scratch"], results["library"]
    expected = json.loads(FIXTURE.read_text(encoding="utf-8"))["logistic"]

    # one input: our gradient descent, scikit-learn and the reference used by the graph agree
    model = library["model"]
    assert abs(scratch["w_hours"] - model.coef_[0, 0]) < 1e-2, "from-scratch w differs from scikit-learn"
    assert abs(scratch["b_hours"] - model.intercept_[0]) < 2e-2, "from-scratch b differs from scikit-learn"
    assert abs(scratch["w_hours"] - expected["passFail"]["w"]) < 1e-3, "w differs from the reference used by the graph"
    assert abs(scratch["b_hours"] - expected["passFail"]["b"]) < 1e-3, "b differs from the reference used by the graph"
    assert np.array_equal(scratch["guesses"], model.predict(library["X"])), "the two models sort a student differently"

    # the snippets use the same students as the graph
    saved = json.loads((DATASETS / "pass-fail.json").read_text(encoding="utf-8"))
    assert [p["x"] for p in saved] == list(scratch["hours"]), "the snippet's data is not the graph's data"
    assert [p["label"] for p in saved] == list(scratch["passed"]), "the snippet's answers are not the graph's answers"

    # two inputs: the data is the "overlap" set of the graph, and the model is the reference model
    overlap = json.loads((DATASETS / "classes.json").read_text(encoding="utf-8"))["overlap"]["points"]
    assert np.allclose(library["points"], [[p["x"], p["y"]] for p in overlap]), "the two-input data is not the graph's data"
    assert np.allclose(library["model2"].coef_[0], expected["overlap"]["w"], atol=1e-2), "two-input weights differ"
    assert abs(library["model2"].intercept_[0] - expected["overlap"]["b"]) < 5e-2, "two-input intercept differs"

    # the loss must fall during training
    final_loss = scratch["log_loss"](scratch["predict_chance"](scratch["hours"]))
    assert final_loss < np.log(2) / 4, "training should bring the loss far below a coin flip"
