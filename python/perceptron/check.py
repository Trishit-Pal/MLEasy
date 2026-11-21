"""The by-hand perceptron must use the data of the graph and behave as the lesson says."""
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]


def check(results: dict) -> None:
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
