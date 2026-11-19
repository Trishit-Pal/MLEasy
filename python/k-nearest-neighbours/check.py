"""The from-scratch k-nearest neighbours, scikit-learn and the browser graph must give the same answers."""
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]


def check(results: dict) -> None:
    scratch, library = results["scratch"], results["library"]

    # the snippets use the "moons" dataset of the graph
    saved = json.loads((ROOT / "src" / "data" / "datasets" / "classes.json").read_text(encoding="utf-8"))["moons"]["points"]
    assert np.allclose(scratch["points"], [[p["x"], p["y"]] for p in saved]), "the snippet's data is not the graph's data"
    assert list(scratch["group"]) == [p["label"] for p in saved], "the snippet's groups are not the graph's groups"

    # the votes for the point (5, 5) are the ones the graph shows (tests/playgrounds/knnState.test.ts uses the same code)
    expected_votes = {1: [1, 0], 5: [2, 3], 15: [6, 9], 25: [13, 12]}
    for k, votes in expected_votes.items():
        winner, ours = scratch["answers"][k]
        assert list(ours) == votes, f"k = {k}: votes {list(ours)} differ from the graph's {votes}"
        assert winner == library["answers"][k], f"k = {k}: the from-scratch group differs from scikit-learn"

    # the same accuracy on the points kept aside, for every k
    for k, value in scratch["accuracy"].items():
        assert abs(value - library["accuracy"][k]) < 1e-9, f"k = {k}: accuracy differs from scikit-learn"
