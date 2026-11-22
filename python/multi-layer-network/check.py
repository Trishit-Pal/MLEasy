"""The snippets must use the data of the graph and show what the lesson says."""
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]


def check(results: dict) -> None:
    scratch, library, pytorch = results["scratch"], results["library"], results["library_pytorch"]

    # the snippets make the "moons" data of the graph themselves
    saved = json.loads((ROOT / "src" / "data" / "datasets" / "classes.json").read_text(encoding="utf-8"))["moons"]["points"]
    for snippet in (library, pytorch):
        assert np.allclose(snippet["points"], [[p["x"], p["y"]] for p in saved]), "not the moons data of the graph"
        assert snippet["group"].tolist() == [p["label"] for p in saved]

    # the forward pass of the lesson: sums (1, 0.5), output sum 0.5, chance 0.6225 (the same numbers as tests/ml/mlp.test.ts)
    assert abs(scratch["z_out"] - 0.5) < 1e-12
    assert abs(scratch["sigmoid"](scratch["z_out"]) - 0.6224593) < 1e-6

    # the hand-set network solves the four corners
    assert scratch["corner_answers"] == [0, 1, 1, 0]

    # two layers without an activation function are the single line 3 * x2 + 1
    assert scratch["one_weights"].tolist() == [[0.0, 3.0]] and scratch["one_bias"].tolist() == [1.0]

    # scikit-learn: one neuron is not enough for the moons, four are; no activation function is no better than one line
    scores = library["scores"]
    assert max(scores[(1,)]) < 0.9, "one hidden neuron must never separate the moons"
    assert sum(score >= 0.95 for score in scores[(4,)]) >= 4, "four neurons must nearly always be enough"
    assert min(scores[(8, 8)]) >= 0.95
    assert max(library["plain_scores"]) < 0.9

    # PyTorch: the loss falls and the moons are learned
    assert pytorch["losses"][-1] < 0.1 < pytorch["losses"][0]
    assert pytorch["accuracy"] >= 0.95
