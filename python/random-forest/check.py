"""A forest is random, so it cannot be equal to scikit-learn tree by tree. It must do about as well on the fresh points."""
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]


# numbers of the math section
def math_section_numbers(results: dict) -> None:
    from math import comb

    from sklearn.ensemble import RandomForestClassifier

    library = results["library"]

    # 1. the share of the points that a bootstrap sample leaves out, (1 - 1/n)^n
    assert round(1 - 1 / 3, 10) == round(2 / 3, 10) and round((2 / 3) ** 3, 10) == round(8 / 27, 10) and round(8 / 27, 3) == 0.296
    assert round((59 / 60) ** 60, 3) == 0.365 and round(60 * (1 - (59 / 60) ** 60)) == 38
    assert round((1 - 1 / 10) ** 10, 3) == 0.349 and round((1 - 1 / 1000) ** 1000, 3) == 0.368
    assert round(1 - (1 - 1 / 1000) ** 1000, 3) == 0.632 and round(1 - (59 / 60) ** 60, 3) == 0.635
    # really draw: 2000 bootstrap samples of 60 points leave out about 36.5% on average
    rng = np.random.default_rng(0)
    left_out = [1 - len(np.unique(rng.integers(0, 60, size=60))) / 60 for _ in range(2000)]
    assert abs(np.mean(left_out) - 0.365) < 0.005

    # 2. the vote of the playground (54 of 100 trees for group A) read as a chance, and the average of three numbers
    assert 54 + 46 == 100 and 54 / 100 == 0.54
    assert (12 + 15 + 18) / 3 == 15
    # scikit-learn averages the chances of the trees; for trees grown to the end every chance is 0 or 1,
    # so the average is the share of the votes: 0.64 at (5, 5) is 64 of the 100 trees
    forest, probe = library["forest"], np.array([[5.0, 5.0]])
    votes = np.bincount([int(t.predict(probe)[0]) for t in forest.estimators_], minlength=2)
    assert list(votes) == [64, 36] and list(forest.predict_proba(probe)[0].round(2)) == [0.64, 0.36]
    assert np.allclose(forest.predict_proba(probe)[0], np.mean([t.predict_proba(probe)[0] for t in forest.estimators_], axis=0))
    # with trees of depth 2 the two ways differ: 65 to 35 votes, but the average chance is 0.55 to 0.45
    points, group = library["points"], library["group"]
    small = RandomForestClassifier(n_estimators=100, max_depth=2, max_features=1, random_state=0).fit(points, group)
    small_votes = np.bincount([int(t.predict(probe)[0]) for t in small.estimators_], minlength=2)
    assert list(small_votes) == [65, 35] and list(small.predict_proba(probe)[0].round(2)) == [0.55, 0.45]

    # without random inputs most trees start with the same input: 95 of 100 bagging trees ask about x2 first, 51 forest trees
    first = lambda model: list(np.bincount([t.tree_.feature[0] for t in model.estimators_], minlength=2))
    assert first(library["bagging"]) == [5, 95] and first(forest) == [49, 51]

    # 3. three independent voters that are right 70% of the time; more voters climb further
    assert round(0.7 ** 3, 3) == 0.343 and round(3 * 0.7 * 0.7 * 0.3, 3) == 0.441 and round(0.343 + 0.441, 3) == 0.784

    def majority(k):
        return sum(comb(k, j) * 0.7 ** j * 0.3 ** (k - j) for j in range(k // 2 + 1, k + 1))

    assert round(majority(3), 3) == 0.784 and majority(3) < majority(5) < majority(7) < majority(11)

    # the condition: voters that are right less than half of the time get worse together (40%: 0.352, 0.317, 0.290)
    def majority_at(k, p):
        return sum(comb(k, j) * p ** j * (1 - p) ** (k - j) for j in range(k // 2 + 1, k + 1))

    assert [round(majority_at(k, 0.4), 3) for k in (3, 5, 7)] == [0.352, 0.317, 0.290]

    # 5. feature_importances_ of a forest: each tree's numbers scaled to sum to 1, then averaged over the trees
    per_tree = np.mean([t.feature_importances_ for t in forest.estimators_], axis=0)
    assert np.allclose(per_tree / per_tree.sum(), forest.feature_importances_)
    assert list(forest.feature_importances_.round(2)) == [0.43, 0.57]
    # adding the raw drops of all the trees first gives other numbers (here only from the third decimal on)
    raw = np.zeros(2)
    for t in forest.estimators_:
        tr, w = t.tree_, t.tree_.weighted_n_node_samples
        for node in np.flatnonzero(tr.children_left != -1):
            left, right = tr.children_left[node], tr.children_right[node]
            raw[tr.feature[node]] += w[node] * tr.impurity[node] - w[left] * tr.impurity[left] - w[right] * tr.impurity[right]
    assert not np.allclose(raw / raw.sum(), forest.feature_importances_, atol=0.0005)


def check(results: dict) -> None:
    math_section_numbers(results)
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
