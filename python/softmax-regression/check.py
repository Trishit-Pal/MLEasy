"""The from-scratch softmax regression, scikit-learn and the browser graph must agree."""
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]


def check(results: dict) -> None:
    scratch, library = results["scratch"], results["library"]

    # the snippets use the "three" dataset of the graph
    saved = json.loads((ROOT / "src" / "data" / "datasets" / "classes.json").read_text(encoding="utf-8"))["three"]["points"]
    assert np.allclose(scratch["points"], [[p["x"], p["y"]] for p in saved]), "the snippet's data is not the graph's data"
    assert list(scratch["group"]) == [p["label"] for p in saved], "the snippet's groups are not the graph's groups"

    # our model and scikit-learn's give the same chances and the same groups
    theirs = library["model"].predict_proba(scratch["new_points"])
    assert np.max(np.abs(scratch["chances"] - theirs)) < 0.02, "chances differ from scikit-learn"
    assert np.array_equal(scratch["chances"].argmax(axis=1), library["model"].predict(scratch["new_points"])), "groups differ"

    # and the same loss as the reference that the graph is tested against
    expected = json.loads((ROOT / "tests" / "fixtures" / "classification.json").read_text(encoding="utf-8"))["softmax"]
    assert abs(scratch["loss"] - expected["loss"]) < 1e-3, "final loss differs from the reference used by the graph"
    assert abs(scratch["accuracy"] - expected["accuracy"]) < 1e-9, "accuracy differs from the reference used by the graph"

    # chances add up to 1
    assert np.allclose(scratch["chances"].sum(axis=1), 1.0)
