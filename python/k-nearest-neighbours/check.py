"""The from-scratch k-nearest neighbours, scikit-learn and the browser graph must give the same answers."""
import json
from pathlib import Path

import numpy as np
from sklearn.neighbors import KNeighborsClassifier

ROOT = Path(__file__).resolve().parents[2]


# numbers of the math section
def math_section_numbers(results: dict) -> None:
    a, b = np.array([1, 2]), np.array([4, 6])
    # 1. the straight-line distance (Pythagoras)
    assert list(np.abs(a - b)) == [3, 4] and 3 ** 2 + 4 ** 2 == 9 + 16 == 25 and np.sqrt(25) == 5
    assert np.linalg.norm(a - b) == 5
    # 2. the city-block distance
    assert abs(1 - 4) + abs(2 - 6) == 3 + 4 == 7 == np.abs(a - b).sum()
    # 3. the vote: five neighbours, B has 3 and A has 2; a tie goes to the group that comes first
    distances = np.array([0.5, 0.8, 1.0, 1.6, 2.0])
    groups = np.array(["B", "A", "B", "A", "B"])
    assert (groups == "B").sum() == 3 and (groups == "A").sum() == 2 and 3 / 5 == 0.6
    assert np.array([2, 2]).argmax() == 0                                   # votes.argmax() in scratch.py
    tie = KNeighborsClassifier(n_neighbors=2).fit([[0.0], [2.0]], [1, 0])
    assert tie.predict([[1.0]])[0] == 0 and list(tie.predict_proba([[1.0]])[0]) == [0.5, 0.5]
    # 4. the weighted vote 1 / d, and a neighbour at the distance 0
    assert 1 / 0.8 == 1.25 and 1 / 1.6 == 0.625 and 1.25 + 0.625 == 1.875 == (1 / distances[groups == "A"]).sum()
    assert 1 / 0.5 == 2 and 1 / 1.0 == 1 and 1 / 2.0 == 0.5 and 2 + 1 + 0.5 == 3.5 == (1 / distances[groups == "B"]).sum()
    assert (1 / 0.5) / (1 / 2.0) == 2 / 0.5 == 4
    zero = KNeighborsClassifier(n_neighbors=3, weights="distance").fit([[0.0], [0.1], [0.2], [5.0]], [0, 1, 1, 1])
    assert zero.predict([[0.0]])[0] == 0 and list(zero.predict_proba([[0.0]])[0]) == [1.0, 0.0]
    # 5. two people, unscaled
    assert 60 - 25 == 35 and 31_000 - 30_000 == 1000 and 35 ** 2 == 1225 and 1000 ** 2 == 1_000_000
    assert round(np.sqrt(1225 + 1_000_000), 1) == 1000.6


def check(results: dict) -> None:
    math_section_numbers(results)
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
