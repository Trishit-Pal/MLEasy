"""The from-scratch naive Bayes, scikit-learn and the browser graph must agree."""
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]


def check(results: dict) -> None:
    scratch, library, text = results["scratch"], results["library"], results["text_example"]

    # the snippets use the "overlap" dataset of the graph
    saved = json.loads((ROOT / "src" / "data" / "datasets" / "classes.json").read_text(encoding="utf-8"))["overlap"]["points"]
    assert np.allclose(scratch["points"], [[p["x"], p["y"]] for p in saved]), "the snippet's data is not the graph's data"
    assert list(scratch["group"]) == [p["label"] for p in saved], "the snippet's groups are not the graph's groups"

    # what the model learned
    model = library["model"]
    assert np.allclose(scratch["share"], model.class_prior_), "shares differ"
    assert np.allclose(scratch["centre"], model.theta_), "centres differ"
    assert np.allclose(scratch["spread"], np.sqrt(model.var_), atol=1e-6), "spreads differ"

    # the chances, against scikit-learn and against the reference that the graph is tested with
    assert np.allclose(scratch["chances"], model.predict_proba(scratch["new_points"]), atol=1e-6), "chances differ from scikit-learn"
    expected = json.loads((ROOT / "tests" / "fixtures" / "classification.json").read_text(encoding="utf-8"))["bayes"]
    at_5_5 = expected["overlap"]["chances"][expected["probes"].index([5.0, 5.0])]
    assert np.allclose(scratch["chances"][0], at_5_5, atol=1e-6), "chances at (5, 5) differ from the reference used by the graph"
    assert abs(scratch["accuracy"] - expected["overlap"]["accuracy"]) < 1e-9, "accuracy differs from the reference"

    # the text example sorts its four new messages sensibly
    answers = list(text["model"].predict(text["counter"].transform(text["new_messages"])))
    assert answers[:2] == ["spam", "normal"], "the two clear messages were sorted wrongly"
    assert np.allclose(text["chances"].sum(axis=1), 1.0)
