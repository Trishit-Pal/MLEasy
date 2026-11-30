"""AdaBoost by hand, scikit-learn's AdaBoost and the browser's AdaBoost must go through the same rounds."""
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]


# numbers of the math section
def math_section_numbers(results: dict) -> None:
    from math import exp, log

    from sklearn.ensemble import AdaBoostClassifier
    from sklearn.tree import DecisionTreeClassifier

    scratch, model = results["scratch"], results["library"]["model"]

    def say(err):
        return 0.5 * log((1 - err) / err)

    # 1. the weighted error of round 1: 9 of the 60 points are wrong, each with the weight 1/60
    points, group = scratch["points"], scratch["group"]
    first = DecisionTreeClassifier(max_depth=1).fit(points, group, sample_weight=np.full(60, 1 / 60))
    assert np.sum(first.predict(points) != group) == 9
    assert round(9 * (1 / 60), 10) == 0.15 and round(scratch["errors"][0], 10) == 0.15

    # 2. the say: the table (0.05, 0.1, 0.15, 0.3, 0.45, 0.5) and the first stump
    table = {0.05: 1.47, 0.1: 1.10, 0.15: 0.87, 0.3: 0.42, 0.45: 0.10, 0.5: 0}
    assert all(round(say(err), 2) == value for err, value in table.items())
    assert round(0.85 / 0.15, 3) == 5.667 and round(log(0.85 / 0.15), 3) == 1.735 and round(say(0.15), 3) == 0.867
    assert round(scratch["says"][0], 3) == 0.867 and round(model.estimator_weights_[0], 3) == 1.735
    # with this say, the wrong and the right points carry the same total weight after the update
    for err in (0.05, 0.15, 0.3, 0.45):
        assert abs(err * exp(say(err)) - (1 - err) * exp(-say(err))) < 1e-12
    # an error of 0: scikit-learn stops and keeps the perfect stump with the weight 1 ("Two separate groups")
    saved = json.loads((ROOT / "src" / "data" / "datasets" / "classes.json").read_text(encoding="utf-8"))["blobs"]["points"]
    blob_x, blob_y = np.array([[p["x"], p["y"]] for p in saved]), np.array([p["label"] for p in saved])
    perfect = AdaBoostClassifier(DecisionTreeClassifier(max_depth=1), n_estimators=10, random_state=0).fit(blob_x, blob_y)
    assert len(perfect.estimators_) == 1 and perfect.estimator_errors_[0] == 0 and perfect.estimator_weights_[0] == 1

    # 3. one round by hand: five points of 0.2, one wrong; err 0.2 and alpha 0.693
    assert round(0.8 / 0.2, 10) == 4 and round(say(0.2), 3) == 0.693 and round(exp(say(0.2)), 10) == 2
    assert round(0.2 * exp(say(0.2)), 10) == 0.4 and round(0.2 * exp(-say(0.2)), 10) == 0.1
    assert round(0.4 + 4 * 0.1, 10) == 0.8 and 0.4 / 0.8 == 0.5 and round(0.1 / 0.8, 10) == 0.125
    # y * h(x) is +1 for a right point and -1 for a wrong one
    assert all((y * h == 1) == (y == h) for y in (1, -1) for h in (1, -1))
    # scikit-learn's way: the stump weight ln((1 - err) / err) is twice alpha, only the wrong point is multiplied
    # by e^(2 alpha) = 4, then the weights are divided by their sum: the same 0.5 and 0.125
    assert round(log(0.8 / 0.2), 10) == round(2 * say(0.2), 10) and round(exp(2 * say(0.2)), 10) == 4
    sk = np.array([0.2 * 4, 0.2, 0.2, 0.2, 0.2])
    assert round(sk.sum(), 10) == 1.6 and np.allclose(sk / sk.sum(), [0.5, 0.125, 0.125, 0.125, 0.125])
    assert np.allclose(model.estimator_weights_, 2 * np.array(scratch["says"]))
    # in scikit-learn 1.8 the weight of a stump also holds ln(K - 1), which is 0 for two groups
    assert model.n_classes_ == 2 and log(model.n_classes_ - 1) == 0

    # the conditions: with half the say (learning rate 0.5) the wrong points carry only a third (err 0.2);
    # with three groups scikit-learn's weight is not twice alpha (it adds ln 2)
    half = 0.5 * say(0.2)
    assert round(0.2 * exp(half) / (0.2 * exp(half) + 0.8 * exp(-half)), 10) == round(1 / 3, 10)
    three = AdaBoostClassifier(DecisionTreeClassifier(max_depth=1), n_estimators=1, random_state=0)
    three.fit(np.array([[i] for i in range(9)]), np.array([0, 0, 0, 1, 1, 1, 2, 2, 2]))
    err3 = three.estimator_errors_[0]
    assert abs(three.estimator_weights_[0] - (log((1 - err3) / err3) + log(2))) < 1e-9
    assert abs(three.estimator_weights_[0] - 2 * say(err3)) > 0.5

    # 4. the final vote of three stumps with the says of rounds 1 to 3
    assert [round(s, 2) for s in scratch["says"][:3]] == [0.87, 0.82, 0.63]
    assert round(0.87 - 0.82 - 0.63, 2) == -0.58


def check(results: dict) -> None:
    math_section_numbers(results)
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
