"""AdaBoost by hand, scikit-learn's AdaBoost and the browser's AdaBoost must go through the same rounds."""
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]


def check(results: dict) -> None:
    scratch, library = results["scratch"], results["library"]

    # the snippets use the "moons" dataset of the graph
    saved = json.loads((ROOT / "src" / "data" / "datasets" / "classes.json").read_text(encoding="utf-8"))["moons"]["points"]
    assert np.allclose(scratch["points"], [[p["x"], p["y"]] for p in saved]), "the snippet's data is not the graph's data"

    # the same errors as scikit-learn in every round; scikit-learn's stump weight is twice our "say"
    model = library["model"]
    assert np.allclose(scratch["errors"], model.estimator_errors_, atol=1e-9), "errors differ from scikit-learn"
    assert np.allclose(2 * np.array(scratch["says"]), model.estimator_weights_, atol=1e-9), "says are not half of scikit-learn's weights"
    assert np.array_equal(scratch["predict"](scratch["points"]), model.predict(scratch["points"])), "predictions differ"

    # and the reference that the browser is tested against
    reference = json.loads((ROOT / "tests" / "fixtures" / "trees.json").read_text(encoding="utf-8"))["adaboost"]["moons"]
    assert np.allclose(scratch["errors"], reference["errors"][:10], atol=1e-9), "errors differ from the reference used by the graph"

    # the weights of the points always add up to 1
    assert abs(scratch["weight"].sum() - 1) < 1e-9
