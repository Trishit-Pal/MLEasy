"""Gradient boosting by hand and scikit-learn's gradient boosting must give the same model, on the data of the graph."""
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]


# numbers of the math section
def math_section_numbers(results: dict) -> None:
    from sklearn.datasets import make_moons
    from sklearn.ensemble import GradientBoostingClassifier, GradientBoostingRegressor
    from sklearn.tree import DecisionTreeRegressor

    scratch, model = results["scratch"], results["library"]["model"]
    trees, start, rate = scratch["trees"], scratch["start"], scratch["learning_rate"]

    # 1. the sum: the start 19.1 (the mean, also in scikit-learn), and x = 1 after two trees and after 100 trees
    assert round(start, 1) == 19.1 and rate == 0.1
    assert model.init_.strategy == "mean" and np.isclose(model.init_.constant_[0][0], scratch["y_train"].mean())
    h1, h2 = trees[0].predict([[1.0]])[0], trees[1].predict([[1.0]])[0]
    assert (round(h1, 2), round(h2, 2)) == (12.22, 11.24) and (round(0.1 * h1, 2), round(0.1 * h2, 2)) == (1.22, 1.12)
    assert round(start + 0.1 * h1 + 0.1 * h2, 2) == 21.44 == round(scratch["predict"]([1.0], 2)[0], 2)
    assert round(19.1 + 1.22 + 1.12, 2) == 21.44
    assert round(scratch["predict"]([1.0])[0], 2) == 34.57

    # 2. the residual of the first training point at the start
    x0, y0 = scratch["x_train"][0, 0], scratch["y_train"][0]
    assert (round(x0, 2), round(y0, 2)) == (2.56, 17.67) and round(y0 - start, 2) == -1.43 and round(17.67 - 19.1, 2) == -1.43

    # 3. two rounds by hand: four points, learning rate 0.5, stumps (checked with scikit-learn's trees)
    X, y = np.array([[1.0], [2.0], [3.0], [4.0]]), np.array([2.0, 4.0, 10.0, 12.0])
    F = np.full(4, y.mean())
    assert y.mean() == 7 and list(y - F) == [-5, -3, 3, 5]
    stump = DecisionTreeRegressor(max_depth=1).fit(X, y - F)
    assert stump.tree_.threshold[0] == 2.5 and list(stump.tree_.value[1:, 0, 0]) == [-4, 4]
    F = F + 0.5 * stump.predict(X)
    assert list(F) == [5, 5, 9, 9] and list(y - F) == [-3, -1, 1, 3]
    stump = DecisionTreeRegressor(max_depth=1).fit(X, y - F)
    assert stump.tree_.threshold[0] == 2.5 and list(stump.tree_.value[1:, 0, 0]) == [-2, 2]
    F = F + 0.5 * stump.predict(X)
    assert list(F) == [4, 4, 10, 10] and list(y - F) == [-2, 0, 0, 2]
    assert (25 + 9 + 9 + 25) / 4 == 17 and (9 + 1 + 1 + 9) / 4 == 5 and (4 + 0 + 0 + 4) / 4 == 2
    assert np.mean((y - np.array([3, 3, 11, 11])) ** 2) == 1                 # the best that one question can do
    # after round 2, "x <= 1.5" and "x <= 3.5" are equally good for the errors -2, 0, 0, 2; scikit-learn takes 1.5
    r = y - F

    def stump_error(left):
        return np.sum((r[left] - r[left].mean()) ** 2) + np.sum((r[~left] - r[~left].mean()) ** 2)

    assert np.isclose(stump_error(X[:, 0] <= 1.5), stump_error(X[:, 0] <= 3.5)) and stump_error(X[:, 0] <= 1.5) < stump_error(X[:, 0] <= 2.5)
    assert DecisionTreeRegressor(max_depth=1).fit(X, r).tree_.threshold[0] == 1.5
    # the losses go on falling: 17, 5, 2, 1, 0.31 (scikit-learn's own boosting, the same settings)
    gb = GradientBoostingRegressor(n_estimators=4, learning_rate=0.5, max_depth=1).fit(X, y)
    losses = [round(np.mean((y - p) ** 2), 2) for p in gb.staged_predict(X)]
    assert losses == [5, 2, 1, 0.31] and np.mean((y - 7) ** 2) == 17

    # 4. the residual is minus the slope of the half squared error (scikit-learn uses this half too)
    assert type(model._loss).__name__ == "HalfSquaredError"
    assert 0.5 * (2 - 7) ** 2 == 12.5 and (2 - 7) ** 2 == 25 and -(2 - 7) == 5
    assert round(0.5 * (2 - 7.001) ** 2, 10) == 12.5050005 and round(5.001 ** 2, 6) == 25.010001
    assert round((0.5 * (2 - 7.001) ** 2 - 12.5) / 0.001, 4) == 5.0005

    # 5. groups: the residual y - p, for the chance 0.8
    assert round(1 - 0.8, 10) == 0.2 and 0 - 0.8 == -0.8
    # scikit-learn's classifier fits its tree to y - p, then gives each leaf a corrected answer, not the mean residual
    pts, grp = make_moons(n_samples=60, noise=0.15, random_state=2)
    clf = GradientBoostingClassifier(n_estimators=1, max_depth=1, learning_rate=1.0, random_state=0).fit(pts, grp)
    assert type(clf._loss).__name__ == "HalfBinomialLoss" and grp.mean() == 0.5
    tree = clf.estimators_[0, 0]
    leaf = tree.apply(pts)
    first = np.unique(leaf)[0]
    assert round((grp[leaf == first] - 0.5).mean(), 2) == 0.46 and round(tree.tree_.value[first, 0, 0], 2) == 1.83
    # each leaf gets sum(y - p) / sum(p (1 - p)), also in round 2, where p differs from point to point
    p = np.full(60, 0.5)
    assert np.isclose(tree.tree_.value[first, 0, 0], np.sum((grp - p)[leaf == first]) / np.sum((p * (1 - p))[leaf == first]))
    two = GradientBoostingClassifier(n_estimators=2, max_depth=1, learning_rate=1.0, random_state=0).fit(pts, grp)
    p = 1 / (1 + np.exp(-two.estimators_[0, 0].predict(pts)))                # the start score is 0 for 30 and 30
    second = two.estimators_[1, 0]
    leaf2 = second.apply(pts)
    for node in np.unique(leaf2):
        here = leaf2 == node
        assert np.isclose(second.tree_.value[node, 0, 0], np.sum((grp - p)[here]) / np.sum((p * (1 - p))[here]))
        assert not np.isclose(second.tree_.value[node, 0, 0], np.mean((grp - p)[here]))
    # the structure of that tree is the stump that is best for the residuals y - p
    plain = DecisionTreeRegressor(max_depth=1, criterion="friedman_mse").fit(pts, grp - 0.5)
    assert plain.tree_.feature[0] == tree.tree_.feature[0] and np.isclose(plain.tree_.threshold[0], tree.tree_.threshold[0])

    # the learning rate is usually between 0 and 1, but scikit-learn also takes a bigger one
    GradientBoostingRegressor(n_estimators=2, learning_rate=2.0).fit(X, y)


def check(results: dict) -> None:
    math_section_numbers(results)
    scratch, library = results["scratch"], results["library"]

    # the snippets make the wavy data of the graph themselves
    wavy = json.loads((ROOT / "src" / "data" / "datasets" / "wavy.json").read_text(encoding="utf-8"))
    for snippet in (scratch, library):
        assert np.allclose(snippet["x"], [p["x"] for p in wavy]) and np.allclose(snippet["y"], [p["y"] for p in wavy]), "not the wavy data"

    # the same prediction as scikit-learn after every number of trees
    model = library["model"]
    for number, theirs in enumerate(model.staged_predict(scratch["x_test"]), start=1):
        assert np.allclose(scratch["predict"](scratch["x_test"], number), theirs, atol=1e-6), f"prediction differs after {number} trees"

    # the same test losses, and the same best number of trees
    assert np.allclose(scratch["test_losses"][1:], library["test_losses"], atol=1e-6), "test losses differ"
    assert scratch["best"] == library["best"], "best number of trees differs"

    # what the lesson says: the training loss ends near zero while the test loss has risen again
    assert np.mean((scratch["y_train"] - scratch["prediction"]) ** 2) < 1
    assert scratch["test_losses"][-1] > scratch["test_losses"][scratch["best"]] + 1
