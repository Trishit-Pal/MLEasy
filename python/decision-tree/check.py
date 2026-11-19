"""The from-scratch tree, scikit-learn's tree and the browser's tree must ask the same questions."""
import json
from pathlib import Path

import numpy as np
from sklearn.tree import DecisionTreeClassifier

ROOT = Path(__file__).resolve().parents[2]


def check(results: dict) -> None:
    scratch, library = results["scratch"], results["library"]

    # the snippets use the "moons" dataset of the graph, and the wavy data
    saved = json.loads((ROOT / "src" / "data" / "datasets" / "classes.json").read_text(encoding="utf-8"))["moons"]["points"]
    assert np.allclose(scratch["points"], [[p["x"], p["y"]] for p in saved]), "the snippet's data is not the graph's data"
    wavy = json.loads((ROOT / "src" / "data" / "datasets" / "wavy.json").read_text(encoding="utf-8"))
    assert np.allclose(library["x"], [p["x"] for p in wavy]) and np.allclose(library["y"], [p["y"] for p in wavy]), "not the wavy data"

    # the same questions as scikit-learn, down to depth 2
    theirs = library["model"].tree_
    ours = scratch["tree"]
    assert ours["feature"] == theirs.feature[0] and abs(ours["threshold"] - theirs.threshold[0]) < 1e-5, "first question differs"
    left, right = theirs.children_left[0], theirs.children_right[0]
    for mine, node in ((ours["yes"], left), (ours["no"], right)):
        assert mine["feature"] == theirs.feature[node] and abs(mine["threshold"] - theirs.threshold[node]) < 1e-5, "a second question differs"

    # the same answers for every training point, at every depth that both versions print
    for max_depth in (1, 2, 3, 8):
        deep = scratch["build_tree"](scratch["points"], scratch["group"], 0, max_depth)
        ours_guesses = np.array([scratch["predict"](deep, p) for p in scratch["points"]])
        sk = DecisionTreeClassifier(max_depth=max_depth, random_state=0).fit(scratch["points"], scratch["group"])
        assert np.array_equal(ours_guesses, sk.predict(scratch["points"])), f"depth {max_depth}: answers differ from scikit-learn"
        assert abs(scratch["accuracy"][max_depth] - library["accuracy"][max_depth]) < 1e-9, f"depth {max_depth}: accuracy differs"

    # and the reference that the browser's tree is tested against
    cases = json.loads((ROOT / "tests" / "fixtures" / "trees.json").read_text(encoding="utf-8"))["classification"]
    reference = next(c for c in cases if c["dataset"] == "moons" and c.get("max_depth") == 2 and "criterion" not in c and "min_samples_leaf" not in c)
    assert ours["feature"] == reference["tree"]["feature"] and abs(ours["threshold"] - reference["tree"]["threshold"]) < 1e-5
    assert abs(scratch["accuracy"][2] - reference["accuracy"]) < 1e-9
