"""Reference answers for the classification lessons, on the small datasets of classes.json and pass-fail.json."""
import numpy as np

from .common import floats, labelled, load

EXACT = {"C": np.inf, "tol": 1e-12, "max_iter": 100_000}   # C = infinity: no penalty


def logistic(classes, pass_fail):
    from sklearn.linear_model import LogisticRegression

    X, y = labelled(classes["overlap"]["points"])
    two_inputs = LogisticRegression(**EXACT).fit(X, y)
    probabilities = two_inputs.predict_proba(X)[:, 1]
    log_loss = float(-np.mean(y * np.log(probabilities) + (1 - y) * np.log(1 - probabilities)))

    hours = np.array([[p["x"]] for p in pass_fail])
    passed = np.array([p["label"] for p in pass_fail])
    one_input = LogisticRegression(**EXACT).fit(hours, passed)

    return {
        "overlap": {"w": floats(two_inputs.coef_[0]), "b": float(two_inputs.intercept_[0]), "loss": log_loss,
                    "at_5_5": float(two_inputs.predict_proba([[5.0, 5.0]])[0, 1])},
        "passFail": {"w": float(one_input.coef_[0, 0]), "b": float(one_input.intercept_[0]),
                     "at_6": float(one_input.predict_proba([[6.0]])[0, 1])},
    }


def softmax(classes):
    from sklearn.linear_model import LogisticRegression

    X3, y3 = labelled(classes["three"]["points"])
    three = LogisticRegression(**EXACT).fit(X3, y3)
    chances3 = three.predict_proba(X3)
    probes = [[5.0, 5.0], [2.0, 2.0], [8.0, 2.0], [5.0, 8.0], [4.0, 4.0], [6.0, 3.0]]
    return {
        "loss": float(-np.mean(np.log(chances3[np.arange(len(y3)), y3]))),
        "accuracy": float(three.score(X3, y3)),
        "probes": probes,
        "chances": [floats(row) for row in three.predict_proba(probes)],
    }


def knn(classes):
    """k-nearest neighbours: the class at every point of a 20 x 20 grid over the graph (row 0 at the bottom)."""
    from sklearn.neighbors import KNeighborsClassifier

    grid_axis = np.linspace(0.25, 9.75, 20)
    grid = np.array([[gx, gy] for gy in grid_axis for gx in grid_axis])
    out = {"gridAxis": floats(grid_axis)}
    for name in ("moons", "three"):
        Xk, yk = labelled(classes[name]["points"])
        out[name] = {}
        for label, settings in {
            "k1": {"n_neighbors": 1},
            "k5": {"n_neighbors": 5},
            "k15": {"n_neighbors": 15},
            "k5_manhattan": {"n_neighbors": 5, "metric": "manhattan"},
            "k5_weighted": {"n_neighbors": 5, "weights": "distance"},
        }.items():
            model = KNeighborsClassifier(**settings).fit(Xk, yk)
            out[name][label] = [int(v) for v in model.predict(grid)]
    return out


def bayes(classes):
    """Gaussian naive Bayes: what it learns for each group, and its chances at a few points (two of them far from all data)."""
    from sklearn.naive_bayes import GaussianNB

    probes = [[5.0, 5.0], [2.0, 2.0], [8.0, 2.0], [5.0, 8.0], [4.0, 4.0], [6.0, 3.0], [0.0, 0.0], [10.0, 10.0]]
    out = {"probes": probes}
    for name in ("overlap", "three"):
        Xb, yb = labelled(classes[name]["points"])
        nb = GaussianNB().fit(Xb, yb)
        out[name] = {
            "priors": floats(nb.class_prior_),
            "means": [floats(row) for row in nb.theta_],
            "variances": [floats(row) for row in nb.var_],
            "chances": [floats(row) for row in nb.predict_proba(probes)],
            "accuracy": float(nb.score(Xb, yb)),
        }
    return out


def svm(classes):
    """Support vector machines: the class at every point of a 40 x 40 grid, the number of support vectors, and (linear) the line."""
    from sklearn.svm import SVC

    svm_axis = np.linspace(0.125, 9.875, 40)
    svm_grid = np.array([[gx, gy] for gy in svm_axis for gx in svm_axis])
    out = {"gridAxis": floats(svm_axis), "cases": []}
    for name, settings in (
        ("overlap", {"kernel": "linear", "C": 1.0}),
        ("overlap", {"kernel": "linear", "C": 0.01}),
        ("blobs", {"kernel": "linear", "C": 1.0}),
        ("moons", {"kernel": "rbf", "C": 1.0, "gamma": 0.5}),
        ("circles", {"kernel": "rbf", "C": 1.0, "gamma": 0.5}),
        ("circles", {"kernel": "linear", "C": 1.0}),
        ("moons", {"kernel": "rbf", "C": 100.0, "gamma": 5.0}),
    ):
        Xs, ys = labelled(classes[name]["points"])
        model = SVC(tol=1e-6, **settings).fit(Xs, ys)
        case = {"dataset": name, **settings, "grid": [int(v) for v in model.predict(svm_grid)],
                "supportVectors": int(model.n_support_.sum()), "accuracy": float(model.score(Xs, ys))}
        if settings["kernel"] == "linear":
            case["w"] = floats(model.coef_[0])
            case["b"] = float(model.intercept_[0])
        out["cases"].append(case)
    return out


def classification():
    classes = load("classes.json")
    pass_fail = load("pass-fail.json")
    # the parts are computed in this fixed order, and the keys are written in the order the saved file has,
    # so running the script again gives the same file byte for byte
    logistic_part = logistic(classes, pass_fail)
    softmax_part = softmax(classes)
    knn_part = knn(classes)
    bayes_part = bayes(classes)
    svm_part = svm(classes)
    return {"svm": svm_part, "bayes": bayes_part, "knn": knn_part, "softmax": softmax_part, "logistic": logistic_part}
