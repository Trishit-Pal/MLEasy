"""The from-scratch tree, scikit-learn's tree and the browser's tree must ask the same questions."""
import json
from pathlib import Path

import numpy as np
from sklearn.tree import DecisionTreeClassifier

ROOT = Path(__file__).resolve().parents[2]


# numbers of the math section
def math_section_numbers(results: dict) -> None:
    from math import log2

    from sklearn.tree import DecisionTreeRegressor

    points, group = results["scratch"]["points"], results["scratch"]["group"]
    gini = results["scratch"]["gini"]

    # 1. Gini as the chance that two picks (the first one put back) differ: 6 of A and 2 of B
    assert (6 / 8, 2 / 8) == (0.75, 0.25)
    assert 0.75 * 0.75 == 0.5625 and 0.25 * 0.25 == 0.0625 and 0.5625 + 0.0625 == 0.625 and 1 - 0.625 == 0.375
    assert 2 * 0.75 * 0.25 == 0.375 == gini(np.array([0] * 6 + [1] * 2))
    pairs = [(a, b) for a in "AAAAAABB" for b in "AAAAAABB"]             # every ordered pair of picks, with the first put back
    assert sum(a != b for a, b in pairs) / len(pairs) == 0.375
    # the table of step 1
    assert gini(np.array([0] * 10)) == 0 and gini(np.array([0] * 5 + [1] * 5)) == 0.5
    assert (1 + 0, 0.5 ** 2, 0.75 ** 2, 0.25 ** 2) == (1, 0.25, 0.5625, 0.0625)

    # 2. entropy with the base 2: log2(0.25) = -2 because 2^-2 = 0.25; the 6-and-2 box; the half-and-half box
    assert log2(1) == 0 and log2(0.5) == -1 and log2(0.25) == -2 and 2 ** -2 == 0.25 and round(log2(0.75), 3) == -0.415
    assert round(0.75 * 0.415, 3) == 0.311 and 0.25 * 2 == 0.5
    assert round(-(0.75 * log2(0.75) + 0.25 * log2(0.25)), 3) == 0.811
    assert -(0.5 * log2(0.5) + 0.5 * log2(0.5)) == 1 and log2(0.5) == -1
    # scikit-learn: the default is Gini; entropy uses the base 2 (30 and 30 give exactly 1) and a pure box gives 0
    assert DecisionTreeClassifier().criterion == "gini"
    by_entropy = DecisionTreeClassifier(criterion="entropy", random_state=0).fit(points, group)
    assert by_entropy.tree_.impurity[0] == 1.0
    leaves = by_entropy.tree_.children_left == -1
    assert np.all(by_entropy.tree_.impurity[leaves] == 0)                # grown to the end: every leaf is pure, no NaN
    # Gini and entropy ask the same first question on the moons data
    by_gini = DecisionTreeClassifier(random_state=0).fit(points, group)
    assert by_entropy.tree_.feature[0] == by_gini.tree_.feature[0] == 1
    assert round(by_entropy.tree_.threshold[0], 2) == round(by_gini.tree_.threshold[0], 2) == 4.60

    # 3. the gain of the first question: x2 <= 4.6 sends 23 points to "yes" and 37 to "no"
    yes, no = group[points[:, 1] <= 4.6], group[points[:, 1] > 4.6]
    assert len(group) == 60 and list(np.bincount(group)) == [30, 30] and gini(group) == 0.5
    assert (len(yes), len(no)) == (23, 37) and list(np.bincount(yes)) == [1, 22] and list(np.bincount(no)) == [29, 8]
    assert (round(1 / 23, 3), round(22 / 23, 3), round(29 / 37, 3), round(8 / 37, 3)) == (0.043, 0.957, 0.784, 0.216)
    assert (round((1 / 23) ** 2, 3), round((22 / 23) ** 2, 3)) == (0.002, 0.915)
    assert (round((29 / 37) ** 2, 3), round((8 / 37) ** 2, 3)) == (0.614, 0.047)
    assert (round(gini(yes), 3), round(gini(no), 3)) == (0.083, 0.339)
    after = 23 / 60 * gini(yes) + 37 / 60 * gini(no)
    assert (round(23 / 60 * gini(yes), 3), round(37 / 60 * gini(no), 3), round(after, 3)) == (0.032, 0.209, 0.241)
    assert round(0.5 - after, 3) == 0.259 == round(results["scratch"]["tree"]["gain"], 3)

    # 4. at most 59 places to cut for each input of 60 points
    assert all(len(np.unique(points[:, j])) - 1 <= 59 for j in range(2))

    # 5. the error of a leaf by hand: the answers 10, 12 and 17
    leaf = np.array([10, 12, 17])
    assert (10 + 12 + 17) / 3 == 13 == leaf.mean() and list(leaf - 13) == [-3, -1, 4]
    assert (-3) ** 2 + (-1) ** 2 + 4 ** 2 == 26 and round(26 / 3, 2) == 8.67 == round(np.var(leaf), 2)
    # the variance divides by n (ddof 0), as numpy's default and scikit-learn's impurity
    assert np.var(leaf) == np.mean((leaf - leaf.mean()) ** 2)
    # 5. the tree for numbers: the wavy data of Part 2
    x, y = results["library"]["x"], results["library"]["y"]
    assert DecisionTreeRegressor().criterion == "squared_error"
    assert len(y) == 40 and round(y.mean(), 1) == 20.5 and round(np.var(y), 1) == 93.8
    left, right = y[x <= 2.28], y[x > 2.28]
    assert (len(left), len(right)) == (18, 22)
    assert (round(left.mean(), 1), round(right.mean(), 1)) == (30.1, 12.7)
    assert (round(np.var(left), 2), round(np.var(right), 2)) == (13.58, 23.71)
    assert (18 / 40, 22 / 40) == (0.45, 0.55)
    assert (round(0.45 * np.var(left), 2), round(0.55 * np.var(right), 2)) == (6.11, 13.04)
    weighted = 0.45 * np.var(left) + 0.55 * np.var(right)
    assert round(weighted, 2) == 19.15 and round(weighted, 1) == 19.2 and round(np.var(y) - weighted, 1) == 74.6
    assert round(93.8 - 19.2, 1) == 74.6
    # scikit-learn's number tree: the same first question, the same errors, and the leaf answers its mean
    stump = DecisionTreeRegressor(max_depth=1).fit(x.reshape(-1, 1), y)
    assert round(stump.tree_.threshold[0], 2) == 2.28
    assert np.allclose(stump.tree_.impurity, [np.var(y), np.var(left), np.var(right)])
    assert np.allclose(stump.tree_.value[1:, 0, 0], [left.mean(), right.mean()])
    # the mean is the best single answer: the slope (2/n) * sum(c - y) is 0 there, and other answers are worse
    assert abs(2 / 18 * np.sum(left.mean() - left)) < 1e-9
    assert all(np.mean((c - left) ** 2) > np.var(left) for c in (left.mean() - 0.5, left.mean() + 0.5))


def check(results: dict) -> None:
    math_section_numbers(results)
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
