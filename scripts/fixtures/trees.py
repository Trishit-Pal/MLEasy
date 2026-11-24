"""Decision trees from scikit-learn, node by node, for the tree module of the browser; then forests and boosting."""
import numpy as np

from .common import floats, labelled, load


def nested(tree, node=0, is_classifier=True):
    count = int(tree.n_node_samples[node])
    out = {"count": count}
    if is_classifier:
        out["classCounts"] = [int(round(v * tree.weighted_n_node_samples[node])) for v in tree.value[node][0]]
    else:
        out["value"] = float(tree.value[node][0][0])
    if tree.children_left[node] != -1:
        out["feature"] = int(tree.feature[node])
        out["threshold"] = float(tree.threshold[node])
        out["left"] = nested(tree, tree.children_left[node], is_classifier)
        out["right"] = nested(tree, tree.children_right[node], is_classifier)
    return out


def classification_trees(classes):
    from sklearn.tree import DecisionTreeClassifier

    cases = []
    for name in ("overlap", "moons", "xor", "three"):
        X, y = labelled(classes[name]["points"])
        for settings in ({"max_depth": 1}, {"max_depth": 2}, {"max_depth": 3}, {"max_depth": None}, {"max_depth": 4, "min_samples_leaf": 5}, {"max_depth": 3, "criterion": "entropy"}):
            model = DecisionTreeClassifier(random_state=0, **settings).fit(X, y)
            cases.append({"dataset": name, **settings, "tree": nested(model.tree_), "accuracy": float(model.score(X, y))})
    return cases


def regression_trees(xs, ys):
    from sklearn.tree import DecisionTreeRegressor

    regression = []
    for depth in (1, 2, 3, 5):
        model = DecisionTreeRegressor(max_depth=depth, random_state=0).fit(xs, ys)
        regression.append({"max_depth": depth, "tree": nested(model.tree_, 0, False), "predictions": floats(model.predict(xs[:8]))})
    return regression


def forests():
    """300 fresh points from the same half moons, and how well scikit-learn does on them."""
    from sklearn.datasets import make_moons
    from sklearn.ensemble import BaggingClassifier, RandomForestClassifier
    from sklearn.tree import DecisionTreeClassifier

    raw, moons_y = make_moons(n_samples=60, noise=0.15, random_state=2)
    low, high = raw.min(axis=0), raw.max(axis=0)
    moons_X = (1 + 8 * (raw - low) / (high - low)).round(3)
    fresh_raw, fresh_y = make_moons(n_samples=300, noise=0.15, random_state=7)
    fresh_X = (1 + 8 * (fresh_raw - low) / (high - low)).round(3)          # the same move and stretch as the 60 points
    single = DecisionTreeClassifier(random_state=0).fit(moons_X, moons_y)
    bagging = BaggingClassifier(DecisionTreeClassifier(), n_estimators=100, random_state=0).fit(moons_X, moons_y)
    forest = RandomForestClassifier(n_estimators=100, max_features=1, oob_score=True, random_state=0).fit(moons_X, moons_y)
    return {
        "fresh": [{"x": float(a), "y": float(b), "label": int(c)} for (a, b), c in zip(fresh_X, fresh_y)],
        "singleTree": float(single.score(fresh_X, fresh_y)),
        "bagging": float(bagging.score(fresh_X, fresh_y)),
        "randomForest": float(forest.score(fresh_X, fresh_y)),
        "randomForestOutOfBag": float(forest.oob_score_),
    }


def adaboost(classes):
    """AdaBoost with stumps: the error and the weight of every round, and the training accuracy after each round."""
    from sklearn.ensemble import AdaBoostClassifier
    from sklearn.tree import DecisionTreeClassifier

    boosting = {}
    for name in ("moons", "overlap", "circles"):
        X, y = labelled(classes[name]["points"])
        model = AdaBoostClassifier(DecisionTreeClassifier(max_depth=1), n_estimators=12, random_state=0).fit(X, y)
        boosting[name] = {
            "errors": floats(model.estimator_errors_[: len(model.estimators_)]),
            "weights": floats(model.estimator_weights_[: len(model.estimators_)]),
            "stumps": [{"feature": int(e.tree_.feature[0]), "threshold": float(e.tree_.threshold[0])} for e in model.estimators_],
            "stagedAccuracy": floats(model.staged_score(X, y)),
        }
    return boosting


def boosted_steps(X, y, ask, rate, depth, rounds=20):
    """Gradient boosting for a number: the prediction after every round."""
    from sklearn.ensemble import GradientBoostingRegressor

    model = GradientBoostingRegressor(criterion="squared_error", n_estimators=rounds, learning_rate=rate, max_depth=depth, random_state=0).fit(X, y)
    return {
        "learningRate": rate,
        "maxDepth": depth,
        "start": float(y.mean()),
        "staged": [floats(row) for row in model.staged_predict(ask)],
        "trainLoss": [float(np.mean((row - y) ** 2)) for row in model.staged_predict(X)],
    }


def gradient_boosting(xs, ys, is_test):
    people = load("age-salary.json")
    people_X = np.array([[row["age"], row["salary"] / 1000] for row in people])
    people_y = np.array([row["spend"] for row in people], dtype=float)
    return {
        "wavy": [boosted_steps(xs[~is_test], ys[~is_test], xs, rate, depth) for rate, depth in ((0.3, 2), (1.0, 1), (0.1, 3), (1.0, 4))],
        "people": [boosted_steps(people_X, people_y, people_X[:12], 0.3, 2)],
    }


def xgb_steps(X, y, ask, rounds, depth, rate, lam, gamma):
    """XGBoost: a penalty on the leaf values (lambda) and a smallest gain for a question (gamma)."""
    import xgboost

    model = xgboost.XGBRegressor(
        tree_method="exact", n_estimators=rounds, max_depth=depth, learning_rate=rate,
        reg_lambda=lam, gamma=gamma, base_score=float(y.mean()), min_child_weight=1,
    ).fit(X, y)
    return {
        "rounds": rounds, "maxDepth": depth, "learningRate": rate, "lambda": lam, "gamma": gamma,
        "staged": [floats(model.predict(ask, iteration_range=(0, k))) for k in range(1, rounds + 1)],
    }


def xgb(xs, ys, is_test):
    tiny_X = np.array([[1.0, 0.0], [2.0, 0.0], [3.0, 0.0], [4.0, 0.0]])
    tiny_y = np.array([2.0, 4.0, 10.0, 12.0])
    return {
        # one stump, added in full: the leaf values and whether the question survives gamma can be read off the predictions
        "tiny": [xgb_steps(tiny_X, tiny_y, tiny_X, 1, 1, 1.0, lam, gamma) for lam, gamma in ((0, 0), (1, 0), (2, 0), (0, 30), (0, 60), (0, 70), (2, 30), (2, 34))],
        "wavy": [
            xgb_steps(xs[~is_test], ys[~is_test], xs, 20, depth, 0.3, lam, gamma)
            for depth, lam, gamma in ((2, 0, 0), (2, 1, 0), (3, 5, 0), (3, 1, 20), (4, 0, 50), (2, 10, 100))
        ],
    }


def trees():
    classes = load("classes.json")
    wavy = load("wavy.json")
    xs = np.array([[p["x"], 0.0] for p in wavy])
    ys = np.array([p["y"] for p in wavy])
    is_test = np.arange(len(wavy)) % 4 == 3                      # every fourth point is kept aside, as in the graph

    cases = classification_trees(classes)
    regression = regression_trees(xs, ys)
    forest_scores = forests()
    boosting = adaboost(classes)
    boosted = gradient_boosting(xs, ys, is_test)
    return {"classification": cases, "regression": regression, "forests": forest_scores, "adaboost": boosting, "gradientBoosting": boosted, "xgboost": xgb(xs, ys, is_test)}
