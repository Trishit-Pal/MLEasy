"""A forest is random, so it cannot be equal to scikit-learn tree by tree. It must do about as well on the fresh points."""
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]


def check(results: dict) -> None:
    scratch, library = results["scratch"], results["library"]

    # the snippets use the "moons" dataset of the graph, and the 300 fresh points that the browser's forest is tested on
    saved = json.loads((ROOT / "src" / "data" / "datasets" / "classes.json").read_text(encoding="utf-8"))["moons"]["points"]
    assert np.allclose(scratch["points"], [[p["x"], p["y"]] for p in saved]), "the snippet's data is not the graph's data"
    reference = json.loads((ROOT / "tests" / "fixtures" / "trees.json").read_text(encoding="utf-8"))["forests"]
    assert np.allclose(scratch["fresh"], [[p["x"], p["y"]] for p in reference["fresh"]]), "not the fresh points of the reference"
    assert list(scratch["fresh_group"]) == [p["label"] for p in reference["fresh"]]

    # scikit-learn's three scores are the reference numbers
    assert abs(library["scores"]["one tree"] - reference["singleTree"]) < 1e-9
    assert abs(library["scores"]["bagging"] - reference["bagging"]) < 1e-9
    assert abs(library["scores"]["random forest"] - reference["randomForest"]) < 1e-9

    # our hand-made forest does about as well as scikit-learn's
    assert abs(scratch["accuracy"][100] - library["scores"]["random forest"]) < 0.05, "the hand-made forest is far from scikit-learn's"
    assert abs(scratch["out_of_bag"] - library["forest"].oob_score_) < 0.08, "out-of-bag scores are far apart"
    assert 0.5 < len(np.unique(scratch["sample"])) / scratch["n"] < 0.75, "a bootstrap sample should hold about 63% of the points"
    assert scratch["count_votes"](scratch["trees"], scratch["new_point"]).sum() == 100, "every tree must give one vote"
