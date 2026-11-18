"""The from-scratch gradient descent, scikit-learn and the browser graph must find the same logistic models."""
import json
from pathlib import Path

import numpy as np

FIXTURE = Path(__file__).resolve().parents[2] / "tests" / "fixtures" / "classification.json"
DATASETS = Path(__file__).resolve().parents[2] / "src" / "data" / "datasets"


def check(results: dict) -> None:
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
