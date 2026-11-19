"""The from-scratch linear SVM, scikit-learn and the browser graph must find the same border."""
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]


def check(results: dict) -> None:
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
    assert abs(scratch["near"] - model.n_support_.sum()) <= 1, "the number of support vectors differs"

    # and both are the reference that the graph is tested against
    cases = json.loads((ROOT / "tests" / "fixtures" / "classification.json").read_text(encoding="utf-8"))["svm"]["cases"]
    reference = next(c for c in cases if c["dataset"] == "overlap" and c["kernel"] == "linear" and c["C"] == 1.0)
    assert np.allclose(model.coef_[0], reference["w"], atol=1e-2), "w differs from the reference used by the graph"
    assert model.n_support_.sum() == reference["supportVectors"], "support vector count differs from the reference"

    # the point of the second part: a straight border fails on the ring, a curved one solves it
    assert library["straight"].score(library["ring_points"], library["ring_group"]) < 0.7
    assert library["rbf_models"][1].score(library["ring_points"], library["ring_group"]) == 1.0
