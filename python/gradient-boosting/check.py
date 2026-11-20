"""Gradient boosting by hand and scikit-learn's gradient boosting must give the same model, on the data of the graph."""
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]


def check(results: dict) -> None:
    scratch, library = results["scratch"], results["library"]

    # the snippets make the wavy data of the graph themselves
    wavy = json.loads((ROOT / "src" / "data" / "datasets" / "wavy.json").read_text(encoding="utf-8"))
    for snippet in (scratch, library):
        assert np.allclose(snippet["x"], [p["x"] for p in wavy]) and np.allclose(snippet["y"], [p["y"] for p in wavy]), "not the wavy data"

    # the same prediction as scikit-learn after every number of trees
    model = library["model"]
    for number, theirs in enumerate(model.staged_predict(scratch["x_test"]), start=1):
        assert np.allclose(scratch["predict"](scratch["x_test"], number), theirs, atol=1e-6), f"prediction differs after {number} trees"

    # the same test losses, and the same best number of trees
    assert np.allclose(scratch["test_losses"][1:], library["test_losses"], atol=1e-6), "test losses differ"
    assert scratch["best"] == library["best"], "best number of trees differs"

    # what the lesson says: the training loss ends near zero while the test loss has risen again
    assert np.mean((scratch["y_train"] - scratch["prediction"]) ** 2) < 1
    assert scratch["test_losses"][-1] > scratch["test_losses"][scratch["best"]] + 1
