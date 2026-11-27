"""The from-scratch softmax regression, scikit-learn and the browser graph must agree."""
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]


# numbers of the math section
def math_section_numbers(results: dict) -> None:
    softmax = results["scratch"]["softmax"]
    # 1. a score, for example: weights 1 and 0.5, intercept -1, the point (2, 2); 3 groups x 2 inputs
    assert 1 * 2 + 0.5 * 2 - 1 == 2 + 1 - 1 == 2 and 3 * 2 == 6
    # 2. softmax of the scores 2, 1, 0 (the table)
    powers = np.exp([2.0, 1.0, 0.0])
    assert [round(v, 2) for v in powers] == [7.39, 2.72, 1] and round(powers.sum(), 2) == 11.11
    assert round(7.39 + 2.72 + 1, 2) == 11.11
    assert [round(v / 11.11, 3) for v in (7.39, 2.72, 1)] == [0.665, 0.245, 0.090]
    chances = softmax(np.array([[2.0, 1.0, 0.0]]))[0]
    assert [round(v, 3) for v in chances] == [0.665, 0.245, 0.090]
    # 2. taking the largest score away: 0, -1, -2, and why the code does it
    assert [round(v, 3) for v in np.exp([0.0, -1.0, -2.0])] == [1, 0.368, 0.135]
    assert round(1 + 0.368 + 0.135, 3) == 1.503 and round(1 / 1.503, 3) == 0.665
    with np.errstate(over="ignore"):
        assert np.isinf(np.exp(1000.0)) and not np.isfinite(np.exp(1000.0))   # too large for the computer
    assert np.exp(0.0) == 1
    assert np.allclose(softmax(np.array([[1000.0, 999.0, 998.0]])), chances)
    assert np.allclose(softmax(np.array([[3.0, 2.0, 1.0]])), chances)
    # 3. the loss: right group B with y = (0, 1, 0); A and C; knowing nothing
    y = np.array([0, 1, 0])
    assert round(-np.sum(y * np.log(chances)), 2) == 1.41 == round(-np.log(0.245), 2)
    assert round(-np.log(0.665), 2) == 0.41 and round(-np.log(chances[0]), 2) == 0.41
    assert round(-np.log(0.090), 2) == 2.41 and round(-np.log(chances[2]), 2) == 2.41
    assert round(-np.log(1 / 3), 3) == 1.099
    assert "    0  1.0986" in (Path(__file__).parent / "scratch.out.txt").read_text(encoding="utf-8")
    # 4. the errors for the right group B
    assert [round(v, 3) for v in (0.665 - 0, 0.245 - 1, 0.090 - 0)] == [0.665, -0.755, 0.090]
    assert [round(v, 3) for v in chances - y] == [0.665, -0.755, 0.090]
    # 5. two groups with the scores 2 and 1, and the sigmoid of their difference
    assert round(np.exp(2), 3) == 7.389 and round(np.exp(1), 3) == 2.718
    assert round(7.389 + 2.718, 3) == 10.107 and round(7.389 / 10.107, 3) == 0.731
    two = softmax(np.array([[2.0, 1.0]]))[0, 0]
    assert round(two, 3) == 0.731 == round(1 / (1 + np.exp(-(2 - 1))), 3)
    assert all(abs(softmax(np.array([[a, c]]))[0, 0] - 1 / (1 + np.exp(-(a - c)))) < 1e-12
               for a, c in [(-3.0, 2.0), (0.5, 0.5), (4.0, -1.0)])
    assert all(abs(softmax(np.array([[a, 0.0]]))[0, 0] - 1 / (1 + np.exp(-a))) < 1e-12 for a in (-2.0, 0.0, 3.0))  # z2 = 0


def check(results: dict) -> None:
    math_section_numbers(results)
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
