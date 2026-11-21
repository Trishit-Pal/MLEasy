"""Writes reference answers from scikit-learn and NumPy for the TypeScript tests.

Run from the project root:  .venv/Scripts/python scripts/make_fixtures.py

The browser algorithms in src/ml/ must agree with these numbers (see tests/ml/).
"""
import json
from pathlib import Path

import numpy as np
from sklearn.linear_model import LinearRegression

ROOT = Path(__file__).resolve().parents[1]
DATASETS = ROOT / "src" / "data" / "datasets"
FIXTURES = ROOT / "tests" / "fixtures"


def linear_regression():
    points = json.loads((DATASETS / "hours-score.json").read_text(encoding="utf-8"))
    x = np.array([p["x"] for p in points])
    y = np.array([p["y"] for p in points])
    n = len(x)

    model = LinearRegression().fit(x.reshape(-1, 1), y)
    w_exact, b_exact = float(model.coef_[0]), float(model.intercept_)
    mse_exact = float(np.mean((w_exact * x + b_exact - y) ** 2))

    # gradient at the starting line w = 0, b = 0
    error = 0.0 * x + 0.0 - y
    grad_at_zero = {"dw": float(2 / n * np.sum(error * x)), "db": float(2 / n * np.sum(error))}

    # plain gradient descent, the same loop the site teaches
    learning_rate, steps = 0.05, 2000
    w, b = 0.0, 0.0
    for _ in range(steps):
        error = w * x + b - y
        w, b = w - learning_rate * (2 / n) * np.sum(error * x), b - learning_rate * (2 / n) * np.sum(error)

    # the same fit after scaling x and y to mean 0 and spread 1
    xs = (x - x.mean()) / x.std()
    ys = (y - y.mean()) / y.std()
    scaled = LinearRegression().fit(xs.reshape(-1, 1), ys)

    return {
        "exact": {"w": w_exact, "b": b_exact, "mse": mse_exact},
        "gradAtZero": grad_at_zero,
        "gd": {"learningRate": learning_rate, "steps": steps, "w": float(w), "b": float(b)},
        "standardized": {"w": float(scaled.coef_[0]), "b": float(scaled.intercept_)},
    }


def optimizers():
    """Each optimizer on the 'valley' surface f = 0.5 x^2 + 10 y^2, in NumPy, checked against PyTorch."""
    import torch

    start = np.array([-4.5, 1.5])
    lr, momentum, decay, beta1, beta2 = 0.04, 0.9, 0.9, 0.9, 0.999
    report_at = (1, 2, 50)

    def grad(p):
        return np.array([p[0], 20 * p[1]])

    def run_numpy(name):
        p = start.copy()
        v = np.zeros(2)       # momentum memory
        g2 = np.zeros(2)      # memory of squared gradients
        m = np.zeros(2)       # Adam's average gradient
        out = {}
        for t in range(1, max(report_at) + 1):
            g = grad(p)
            if name == "gd":
                p = p - lr * g
            elif name == "momentum":
                v = momentum * v + g
                p = p - lr * v
            elif name == "nesterov":
                v = momentum * v + g
                p = p - lr * (g + momentum * v)
            elif name == "adagrad":
                g2 = g2 + g ** 2
                p = p - lr * g / (np.sqrt(g2) + 1e-10)
            elif name == "rmsprop":
                g2 = decay * g2 + (1 - decay) * g ** 2
                p = p - lr * g / (np.sqrt(g2) + 1e-8)
            elif name == "adam":
                m = beta1 * m + (1 - beta1) * g
                g2 = beta2 * g2 + (1 - beta2) * g ** 2
                m_hat = m / (1 - beta1 ** t)
                g2_hat = g2 / (1 - beta2 ** t)
                p = p - lr * m_hat / (np.sqrt(g2_hat) + 1e-8)
            if t in report_at:
                out[str(t)] = {"x": float(p[0]), "y": float(p[1])}
        return out

    def run_torch(name):
        p = torch.tensor(start, dtype=torch.float64, requires_grad=True)
        make = {
            "gd": lambda: torch.optim.SGD([p], lr=lr),
            "momentum": lambda: torch.optim.SGD([p], lr=lr, momentum=momentum),
            "nesterov": lambda: torch.optim.SGD([p], lr=lr, momentum=momentum, nesterov=True),
            "adagrad": lambda: torch.optim.Adagrad([p], lr=lr, eps=1e-10),
            "rmsprop": lambda: torch.optim.RMSprop([p], lr=lr, alpha=decay, eps=1e-8),
            "adam": lambda: torch.optim.Adam([p], lr=lr, betas=(beta1, beta2), eps=1e-8),
        }
        opt = make[name]()
        for _ in range(max(report_at)):
            opt.zero_grad()
            loss = 0.5 * p[0] ** 2 + 10 * p[1] ** 2
            loss.backward()
            opt.step()
        return p.detach().numpy()

    runs = {}
    for name in ("gd", "momentum", "nesterov", "adagrad", "rmsprop", "adam"):
        runs[name] = run_numpy(name)
        ours = np.array([runs[name]["50"]["x"], runs[name]["50"]["y"]])
        assert np.allclose(ours, run_torch(name), atol=1e-9), f"{name}: NumPy and PyTorch disagree"

    total, base = 100, 0.1
    schedules = {}
    for step in (0, 10, 50, 99):
        schedules[str(step)] = {
            "constant": base,
            "step": base * 0.5 ** (step // (total // 4)),
            "exponential": base * 0.01 ** (step / total),
            "cosine": base * 0.5 * (1 + np.cos(np.pi * step / total)),
        }

    return {
        "start": {"x": float(start[0]), "y": float(start[1])},
        "hyper": {"learningRate": lr, "momentum": momentum, "decay": decay, "beta1": beta1, "beta2": beta2},
        "runs": runs,
        "schedule": {"base": base, "totalSteps": total, "at": schedules},
    }


def core():
    """Reference numbers for the 'core ideas' lessons: polynomial fits and quality metrics."""
    from sklearn import metrics
    from sklearn.linear_model import Ridge
    from sklearn.preprocessing import PolynomialFeatures

    points = json.loads((DATASETS / "wavy.json").read_text(encoding="utf-8"))
    x = np.array([p["x"] for p in points])
    y = np.array([p["y"] for p in points])
    x_train, y_train = x[:20], y[:20]
    x_test, y_test = x[20:], y[20:]
    ask = np.array([0.5, 2.5, 4.5])

    lo, hi = x_train.min(), x_train.max()

    def scaled(v):
        return 2 * (v - lo) / (hi - lo) - 1

    poly = {}
    for degree in (1, 3, 9):
        coefficients = np.polyfit(x_train, y_train, degree)
        poly[str(degree)] = {
            "predict": [float(v) for v in np.polyval(coefficients, ask)],
            "trainMse": float(np.mean((np.polyval(coefficients, x_train) - y_train) ** 2)),
            "testMse": float(np.mean((np.polyval(coefficients, x_test) - y_test) ** 2)),
        }

    ridge = {}
    for degree, alpha in ((9, 0.1), (5, 10.0)):
        features = PolynomialFeatures(degree, include_bias=False)
        model = Ridge(alpha=alpha).fit(features.fit_transform(scaled(x_train).reshape(-1, 1)), y_train)
        ridge[f"{degree}-{alpha}"] = {
            "degree": degree,
            "ridge": alpha,
            "predict": [float(v) for v in model.predict(features.transform(scaled(ask).reshape(-1, 1)))],
        }

    rows = json.loads((DATASETS / "scores.json").read_text(encoding="utf-8"))
    score = np.array([r["score"] for r in rows])
    label = np.array([r["label"] for r in rows])
    classification = {}
    for threshold in (0.3, 0.5, 0.7):
        guess = (score >= threshold).astype(int)
        tn, fp, fn, tp = metrics.confusion_matrix(label, guess).ravel()
        classification[str(threshold)] = {
            "tp": int(tp), "fp": int(fp), "tn": int(tn), "fn": int(fn),
            "accuracy": float(metrics.accuracy_score(label, guess)),
            "precision": float(metrics.precision_score(label, guess)),
            "recall": float(metrics.recall_score(label, guess)),
            "f1": float(metrics.f1_score(label, guess)),
        }

    line_guess = 7.5 * x_test + 3.0   # any fixed line, to have errors to measure
    regression = {
        "yTrue": [float(v) for v in y_test],
        "yPred": [float(v) for v in line_guess],
        "mae": float(metrics.mean_absolute_error(y_test, line_guess)),
        "mse": float(metrics.mean_squared_error(y_test, line_guess)),
        "rmse": float(np.sqrt(metrics.mean_squared_error(y_test, line_guess))),
        "r2": float(metrics.r2_score(y_test, line_guess)),
    }

    return {
        "ask": [float(v) for v in ask],
        "poly": poly,
        "ridge": ridge,
        "classification": classification,
        "auc": float(metrics.roc_auc_score(label, score)),
        "regression": regression,
    }


def scaling():
    """Reference numbers for the feature scaling lesson: the two scalers and a two-input linear regression."""
    from sklearn.preprocessing import MinMaxScaler, StandardScaler

    rows = json.loads((DATASETS / "age-salary.json").read_text(encoding="utf-8"))
    X = np.array([[r["age"], r["salary"]] for r in rows])
    y = np.array([r["spend"] for r in rows])

    out = {}
    for name, scaler in (("none", None), ("minmax", MinMaxScaler()), ("standard", StandardScaler())):
        Xs = X if scaler is None else scaler.fit_transform(X)
        model = LinearRegression().fit(Xs, y)
        loss = float(np.mean((model.predict(Xs) - y) ** 2))
        centred = Xs - Xs.mean(axis=0)
        curvature = np.linalg.eigvalsh(2 / len(y) * centred.T @ centred)   # steepness of the loss in its two main directions
        out[name] = {
            "firstRow": [float(v) for v in Xs[0]],
            "weights": [float(v) for v in model.coef_],
            "bestLoss": loss,
            "flattest": float(curvature[0]),
            "steepest": float(curvature[1]),
        }
    return out


def probability():
    """Reference values of the bell curve (normal distribution) from SciPy."""
    from scipy.stats import norm

    cases = [(0.0, 0.0, 1.0), (1.0, 0.0, 1.0), (-1.96, 0.0, 1.0), (1.0, 2.0, 0.5), (170.0, 165.0, 7.0), (-3.2, 1.0, 2.5)]
    points = [{"x": x, "mean": m, "sd": s, "pdf": float(norm.pdf(x, m, s)), "cdf": float(norm.cdf(x, m, s))} for x, m, s in cases]
    between = [
        {"a": a, "b": b, "mean": m, "sd": s, "probability": float(norm.cdf(b, m, s) - norm.cdf(a, m, s))}
        for a, b, m, s in [(-1, 1, 0, 1), (-2, 2, 0, 1), (-3, 3, 0, 1), (160, 175, 165, 7), (0.5, 0.6, 0, 1)]
    ]
    return {"points": points, "between": between}


def regression():
    """Polynomial fits of the stopping-distance data, with coefficients for plain x (lowest power first)."""
    from numpy.polynomial import polynomial as P

    data = json.loads((DATASETS / "braking.json").read_text(encoding="utf-8"))
    x = np.array([p["x"] for p in data])
    y = np.array([p["y"] for p in data])
    fits = {}
    for degree in (1, 2, 3):
        coefficients = P.polyfit(x, y, degree)
        loss = float(np.mean((P.polyval(x, coefficients) - y) ** 2))
        fits[str(degree)] = {"coefficients": [float(c) for c in coefficients], "loss": loss, "at130": float(P.polyval(130.0, coefficients))}
    return {"braking": fits}


def regularized():
    """Ridge, lasso and elastic net on a degree 9 curve through the first 15 points of the wavy data."""
    from sklearn.linear_model import ElasticNet, Lasso, Ridge

    data = json.loads((DATASETS / "wavy.json").read_text(encoding="utf-8"))[:15]
    x = np.array([p["x"] for p in data])
    y = np.array([p["y"] for p in data])
    t = 2 * (x - x.min()) / (x.max() - x.min()) - 1                 # squeezed into -1..1, as in the browser
    table = np.column_stack([t ** power for power in range(1, 10)])
    table = (table - table.mean(axis=0)) / table.std(axis=0)        # every column: mean 0, spread 1

    def numbers(model):
        model.fit(table, y)
        return {"weights": [float(w) for w in model.coef_], "intercept": float(model.intercept_)}

    exact = {"max_iter": 1_000_000, "tol": 1e-12}
    return {
        "ridge": {str(alpha): numbers(Ridge(alpha=alpha)) for alpha in (0.01, 1.0, 100.0)},
        "lasso": {str(alpha): numbers(Lasso(alpha=alpha, **exact)) for alpha in (0.01, 0.1, 1.0, 5.0)},
        "elastic": {str(alpha): numbers(ElasticNet(alpha=alpha, l1_ratio=0.5, **exact)) for alpha in (0.01, 0.1, 1.0)},
    }


def classification():
    """Reference answers for the classification lessons, on the small datasets of classes.json and pass-fail.json."""
    from sklearn.linear_model import LogisticRegression

    classes = json.loads((DATASETS / "classes.json").read_text(encoding="utf-8"))
    pass_fail = json.loads((DATASETS / "pass-fail.json").read_text(encoding="utf-8"))

    def table(name):
        points = classes[name]["points"]
        return np.array([[p["x"], p["y"]] for p in points]), np.array([p["label"] for p in points])

    exact = {"C": np.inf, "tol": 1e-12, "max_iter": 100_000}   # C = infinity: no penalty

    X, y = table("overlap")
    two_inputs = LogisticRegression(**exact).fit(X, y)
    probabilities = two_inputs.predict_proba(X)[:, 1]
    log_loss = float(-np.mean(y * np.log(probabilities) + (1 - y) * np.log(1 - probabilities)))

    hours = np.array([[p["x"]] for p in pass_fail])
    passed = np.array([p["label"] for p in pass_fail])
    one_input = LogisticRegression(**exact).fit(hours, passed)

    X3, y3 = table("three")
    three = LogisticRegression(**exact).fit(X3, y3)
    chances3 = three.predict_proba(X3)
    probes = [[5.0, 5.0], [2.0, 2.0], [8.0, 2.0], [5.0, 8.0], [4.0, 4.0], [6.0, 3.0]]
    softmax = {
        "loss": float(-np.mean(np.log(chances3[np.arange(len(y3)), y3]))),
        "accuracy": float(three.score(X3, y3)),
        "probes": probes,
        "chances": [[float(v) for v in row] for row in three.predict_proba(probes)],
    }

    from sklearn.neighbors import KNeighborsClassifier

    # k-nearest neighbours: the class at every point of a 20 x 20 grid over the graph (row 0 at the bottom)
    grid_axis = np.linspace(0.25, 9.75, 20)
    grid = np.array([[gx, gy] for gy in grid_axis for gx in grid_axis])
    knn = {"gridAxis": [float(v) for v in grid_axis]}
    for name in ("moons", "three"):
        Xk, yk = table(name)
        knn[name] = {}
        for label, settings in {
            "k1": {"n_neighbors": 1},
            "k5": {"n_neighbors": 5},
            "k15": {"n_neighbors": 15},
            "k5_manhattan": {"n_neighbors": 5, "metric": "manhattan"},
            "k5_weighted": {"n_neighbors": 5, "weights": "distance"},
        }.items():
            model = KNeighborsClassifier(**settings).fit(Xk, yk)
            knn[name][label] = [int(v) for v in model.predict(grid)]

    from sklearn.naive_bayes import GaussianNB

    # Gaussian naive Bayes: what it learns for each group, and its chances at a few points (two of them far from all data)
    bayes_probes = [[5.0, 5.0], [2.0, 2.0], [8.0, 2.0], [5.0, 8.0], [4.0, 4.0], [6.0, 3.0], [0.0, 0.0], [10.0, 10.0]]
    bayes = {"probes": bayes_probes}
    for name in ("overlap", "three"):
        Xb, yb = table(name)
        nb = GaussianNB().fit(Xb, yb)
        bayes[name] = {
            "priors": [float(v) for v in nb.class_prior_],
            "means": [[float(v) for v in row] for row in nb.theta_],
            "variances": [[float(v) for v in row] for row in nb.var_],
            "chances": [[float(v) for v in row] for row in nb.predict_proba(bayes_probes)],
            "accuracy": float(nb.score(Xb, yb)),
        }

    from sklearn.svm import SVC

    # support vector machines: the class at every point of a 40 x 40 grid, the number of support vectors, and (linear) the line
    svm_axis = np.linspace(0.125, 9.875, 40)
    svm_grid = np.array([[gx, gy] for gy in svm_axis for gx in svm_axis])
    svm = {"gridAxis": [float(v) for v in svm_axis], "cases": []}
    for name, settings in (
        ("overlap", {"kernel": "linear", "C": 1.0}),
        ("overlap", {"kernel": "linear", "C": 0.01}),
        ("blobs", {"kernel": "linear", "C": 1.0}),
        ("moons", {"kernel": "rbf", "C": 1.0, "gamma": 0.5}),
        ("circles", {"kernel": "rbf", "C": 1.0, "gamma": 0.5}),
        ("circles", {"kernel": "linear", "C": 1.0}),
        ("moons", {"kernel": "rbf", "C": 100.0, "gamma": 5.0}),
    ):
        Xs, ys = table(name)
        model = SVC(tol=1e-6, **settings).fit(Xs, ys)
        case = {"dataset": name, **settings, "grid": [int(v) for v in model.predict(svm_grid)],
                "supportVectors": int(model.n_support_.sum()), "accuracy": float(model.score(Xs, ys))}
        if settings["kernel"] == "linear":
            case["w"] = [float(v) for v in model.coef_[0]]
            case["b"] = float(model.intercept_[0])
        svm["cases"].append(case)

    return {
        "svm": svm,
        "bayes": bayes,
        "knn": knn,
        "softmax": softmax,
        "logistic": {
            "overlap": {"w": [float(v) for v in two_inputs.coef_[0]], "b": float(two_inputs.intercept_[0]), "loss": log_loss,
                        "at_5_5": float(two_inputs.predict_proba([[5.0, 5.0]])[0, 1])},
            "passFail": {"w": float(one_input.coef_[0, 0]), "b": float(one_input.intercept_[0]),
                         "at_6": float(one_input.predict_proba([[6.0]])[0, 1])},
        },
    }


def trees():
    """Decision trees from scikit-learn, node by node, for the tree module of the browser."""
    from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

    classes = json.loads((DATASETS / "classes.json").read_text(encoding="utf-8"))
    wavy = json.loads((DATASETS / "wavy.json").read_text(encoding="utf-8"))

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

    cases = []
    for name in ("overlap", "moons", "xor", "three"):
        points = classes[name]["points"]
        X = np.array([[p["x"], p["y"]] for p in points])
        y = np.array([p["label"] for p in points])
        for settings in ({"max_depth": 1}, {"max_depth": 2}, {"max_depth": 3}, {"max_depth": None}, {"max_depth": 4, "min_samples_leaf": 5}, {"max_depth": 3, "criterion": "entropy"}):
            model = DecisionTreeClassifier(random_state=0, **settings).fit(X, y)
            cases.append({"dataset": name, **settings, "tree": nested(model.tree_), "accuracy": float(model.score(X, y))})

    xs = np.array([[p["x"], 0.0] for p in wavy])
    ys = np.array([p["y"] for p in wavy])
    regression = []
    for depth in (1, 2, 3, 5):
        model = DecisionTreeRegressor(max_depth=depth, random_state=0).fit(xs, ys)
        regression.append({"max_depth": depth, "tree": nested(model.tree_, 0, False), "predictions": [float(v) for v in model.predict(xs[:8])]})

    # ---- forests: 300 fresh points from the same half moons, and how well scikit-learn does on them ----
    from sklearn.datasets import make_moons
    from sklearn.ensemble import BaggingClassifier, RandomForestClassifier

    raw, moons_y = make_moons(n_samples=60, noise=0.15, random_state=2)
    low, high = raw.min(axis=0), raw.max(axis=0)
    moons_X = (1 + 8 * (raw - low) / (high - low)).round(3)
    fresh_raw, fresh_y = make_moons(n_samples=300, noise=0.15, random_state=7)
    fresh_X = (1 + 8 * (fresh_raw - low) / (high - low)).round(3)          # the same move and stretch as the 60 points
    single = DecisionTreeClassifier(random_state=0).fit(moons_X, moons_y)
    bagging = BaggingClassifier(DecisionTreeClassifier(), n_estimators=100, random_state=0).fit(moons_X, moons_y)
    forest = RandomForestClassifier(n_estimators=100, max_features=1, oob_score=True, random_state=0).fit(moons_X, moons_y)
    forests = {
        "fresh": [{"x": float(a), "y": float(b), "label": int(c)} for (a, b), c in zip(fresh_X, fresh_y)],
        "singleTree": float(single.score(fresh_X, fresh_y)),
        "bagging": float(bagging.score(fresh_X, fresh_y)),
        "randomForest": float(forest.score(fresh_X, fresh_y)),
        "randomForestOutOfBag": float(forest.oob_score_),
    }

    # ---- AdaBoost with stumps: the error and the weight of every round, and the training accuracy after each round ----
    from sklearn.ensemble import AdaBoostClassifier

    boosting = {}
    for name in ("moons", "overlap", "circles"):
        points = classes[name]["points"]
        X = np.array([[p["x"], p["y"]] for p in points])
        y = np.array([p["label"] for p in points])
        model = AdaBoostClassifier(DecisionTreeClassifier(max_depth=1), n_estimators=12, random_state=0).fit(X, y)
        boosting[name] = {
            "errors": [float(v) for v in model.estimator_errors_[: len(model.estimators_)]],
            "weights": [float(v) for v in model.estimator_weights_[: len(model.estimators_)]],
            "stumps": [{"feature": int(e.tree_.feature[0]), "threshold": float(e.tree_.threshold[0])} for e in model.estimators_],
            "stagedAccuracy": [float(v) for v in model.staged_score(X, y)],
        }

    # ---- gradient boosting for a number: the prediction after every round ----
    from sklearn.ensemble import GradientBoostingRegressor

    is_test = np.arange(len(wavy)) % 4 == 3                      # every fourth point is kept aside, as in the graph
    people = json.loads((DATASETS / "age-salary.json").read_text(encoding="utf-8"))
    people_X = np.array([[row["age"], row["salary"] / 1000] for row in people])
    people_y = np.array([row["spend"] for row in people], dtype=float)

    def staged(X, y, ask, rate, depth, rounds=20):
        model = GradientBoostingRegressor(criterion="squared_error", n_estimators=rounds, learning_rate=rate, max_depth=depth, random_state=0).fit(X, y)
        return {
            "learningRate": rate,
            "maxDepth": depth,
            "start": float(y.mean()),
            "staged": [[float(v) for v in row] for row in model.staged_predict(ask)],
            "trainLoss": [float(np.mean((row - y) ** 2)) for row in model.staged_predict(X)],
        }

    gradient_boosting = {
        "wavy": [staged(xs[~is_test], ys[~is_test], xs, rate, depth) for rate, depth in ((0.3, 2), (1.0, 1), (0.1, 3), (1.0, 4))],
        "people": [staged(people_X, people_y, people_X[:12], 0.3, 2)],
    }

    # ---- XGBoost: a penalty on the leaf values (lambda) and a smallest gain for a question (gamma) ----
    import xgboost

    def xgb_staged(X, y, ask, rounds, depth, rate, lam, gamma):
        model = xgboost.XGBRegressor(
            tree_method="exact", n_estimators=rounds, max_depth=depth, learning_rate=rate,
            reg_lambda=lam, gamma=gamma, base_score=float(y.mean()), min_child_weight=1,
        ).fit(X, y)
        return {
            "rounds": rounds, "maxDepth": depth, "learningRate": rate, "lambda": lam, "gamma": gamma,
            "staged": [[float(v) for v in model.predict(ask, iteration_range=(0, k))] for k in range(1, rounds + 1)],
        }

    tiny_X = np.array([[1.0, 0.0], [2.0, 0.0], [3.0, 0.0], [4.0, 0.0]])
    tiny_y = np.array([2.0, 4.0, 10.0, 12.0])
    xgb = {
        # one stump, added in full: the leaf values and whether the question survives gamma can be read off the predictions
        "tiny": [xgb_staged(tiny_X, tiny_y, tiny_X, 1, 1, 1.0, lam, gamma) for lam, gamma in ((0, 0), (1, 0), (2, 0), (0, 30), (0, 60), (0, 70), (2, 30), (2, 34))],
        "wavy": [
            xgb_staged(xs[~is_test], ys[~is_test], xs, 20, depth, 0.3, lam, gamma)
            for depth, lam, gamma in ((2, 0, 0), (2, 1, 0), (3, 5, 0), (3, 1, 20), (4, 0, 50), (2, 10, 100))
        ],
    }

    return {"classification": cases, "regression": regression, "forests": forests, "adaboost": boosting, "gradientBoosting": gradient_boosting, "xgboost": xgb}


def unsupervised():
    """Reference answers for the unsupervised lessons, on the datasets of clusters.json."""
    from sklearn.cluster import KMeans

    clusters = json.loads((DATASETS / "clusters.json").read_text(encoding="utf-8"))

    def points_of(name):
        return np.array([[p["x"], p["y"]] for p in clusters[name]["points"]])

    # ---- k-means from given starting centres (some of the points), run until no point changes its group ----
    kmeans = []
    for name, start in (("blobs", [0, 1, 2]), ("blobs", [3, 4, 5]), ("uneven", [0, 40, 70]), ("moons", [0, 1]), ("stretched", [0, 30, 60]), ("rings", [0, 1, 2, 3]), ("blobs", [10])):
        X = points_of(name)
        model = KMeans(n_clusters=len(start), init=X[start], n_init=1, algorithm="lloyd", tol=0, max_iter=300).fit(X)
        kmeans.append({
            "dataset": name,
            "start": start,
            "centres": [[float(a), float(b)] for a, b in model.cluster_centers_],
            "labels": [int(v) for v in model.labels_],
            "inertia": float(model.inertia_),
        })

    # ---- hierarchical clustering: every merge, and the groups when the tree is cut into k clusters ----
    from scipy.cluster.hierarchy import fcluster, linkage

    hierarchical = []
    for name in ("blobs", "moons", "uneven"):
        X = points_of(name)
        for method in ("single", "complete", "average", "ward"):
            Z = linkage(X, method=method)
            hierarchical.append({
                "dataset": name,
                "linkage": method,
                "distances": [float(v) for v in Z[:, 2]],
                "sizes": [int(v) for v in Z[:, 3]],
                "cuts": {str(k): [int(v) for v in fcluster(Z, k, criterion="maxclust")] for k in (2, 3, 4)},
            })
    line = np.array([[1.0, 0.0], [2.0, 0.0], [4.5, 0.0], [8.0, 0.0], [9.2, 0.0]])      # the five points of the lesson's example
    by_hand = {method: [[float(v) for v in row] for row in linkage(line, method=method)] for method in ("single", "complete", "average", "ward")}

    # ---- DBSCAN: the cluster of every point (-1 = noise) and which points are core points ----
    from sklearn.cluster import DBSCAN

    dbscan = []
    for name, eps, min_points in (
        ("moons", 0.6, 4), ("moons", 0.3, 4), ("moons", 1.5, 4), ("rings", 0.7, 4), ("rings", 0.7, 8),
        ("blobs", 0.6, 4), ("uneven", 0.4, 4), ("uneven", 0.9, 4), ("withOutliers", 0.8, 5), ("stretched", 0.5, 3),
    ):
        X = points_of(name)
        model = DBSCAN(eps=eps, min_samples=min_points).fit(X)
        dbscan.append({
            "dataset": name, "eps": eps, "minPoints": min_points,
            "labels": [int(v) for v in model.labels_],
            "core": [int(v) for v in model.core_sample_indices_],
        })

    # ---- Gaussian mixtures: the model after a given number of EM rounds, from given starting values ----
    # start: equal shares, the given points as means, and round bells with a spread of 1 (the identity matrix)
    import warnings

    from sklearn.exceptions import ConvergenceWarning
    from sklearn.mixture import GaussianMixture

    mixtures = []
    for name, start in (("stretched", [0, 30, 60]), ("blobs", [0, 1, 2]), ("uneven", [0, 40, 70]), ("moons", [0, 1]), ("blobs", [5]), ("stripes", [0, 50])):
        X = points_of(name)
        k = len(start)
        rounds = {}
        for count in (1, 2, 5, 20, 60):
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", ConvergenceWarning)     # the run is stopped on purpose after "count" rounds
                model = GaussianMixture(
                    n_components=k, covariance_type="full", tol=0.0, max_iter=count, reg_covar=1e-6,
                    weights_init=np.full(k, 1 / k), means_init=X[start], precisions_init=np.array([np.eye(2)] * k),
                ).fit(X)
            rounds[str(count)] = {
                "weights": [float(v) for v in model.weights_],
                "means": [[float(a), float(b)] for a, b in model.means_],
                "covariances": [[[float(v) for v in row] for row in matrix] for matrix in model.covariances_],
                "meanLogLikelihood": float(model.score(X)),      # of the finished model, for every point on average
                "responsibilities": [[float(v) for v in row] for row in model.predict_proba(X[:6])],
            }
        mixtures.append({"dataset": name, "start": start, "rounds": rounds})

    # ---- PCA: the mean, the directions, and the spread along each direction ----
    from sklearn.decomposition import PCA

    cloud = json.loads((DATASETS / "cloud3d.json").read_text(encoding="utf-8"))
    tables = {name: points_of(name) for name in ("stretched", "stripes", "blobs", "rings")}
    tables["cloud3d"] = np.array([[p["x"], p["y"], p["z"]] for p in cloud])
    pca = []
    for name, X in tables.items():
        model = PCA().fit(X)
        pca.append({
            "dataset": name,
            "mean": [float(v) for v in model.mean_],
            "components": [[float(v) for v in row] for row in model.components_],
            "variances": [float(v) for v in model.explained_variance_],
            "ratios": [float(v) for v in model.explained_variance_ratio_],
            "projected": [[float(v) for v in row] for row in model.transform(X[:5])],
            "rebuiltFromOne": [[float(v) for v in row] for row in PCA(n_components=1).fit(X).inverse_transform(PCA(n_components=1).fit_transform(X))[:5]],
        })
    symmetric = [[[2.0, 1.0], [1.0, 2.0]], [[4.0, 0.0], [0.0, 1.0]], [[3.0, 1.0, 0.5], [1.0, 2.0, 0.2], [0.5, 0.2, 1.0]], [[1.0, 1.0], [1.0, 1.0]], [[5.0, 0.0, 0.0], [0.0, 5.0, 0.0], [0.0, 0.0, 5.0]]]
    eigen = []
    for matrix in symmetric:
        values, vectors = np.linalg.eigh(np.array(matrix))
        eigen.append({"matrix": matrix, "values": [float(v) for v in values[::-1]], "vectors": [[float(v) for v in vectors[:, i]] for i in range(len(values) - 1, -1, -1)]})

    # ---- anomaly detection ----
    from sklearn.ensemble import IsolationForest

    anomaly = []
    for name in ("withOutliers", "blobs", "moons", "stripes"):
        X = points_of(name)
        centred = X - X.mean(axis=0)
        inverse = np.linalg.inv(np.cov(X, rowvar=False))                 # the covariance matrix with n - 1 below the line
        spreads = np.sqrt(np.sum(centred @ inverse * centred, axis=1))   # the distance from the mean, measured in spreads
        forest = IsolationForest(n_estimators=300, max_samples=min(64, len(X)), random_state=0).fit(X)
        anomaly.append({
            "dataset": name,
            "distanceInSpreads": [float(v) for v in spreads],
            "isolationScore": [float(v) for v in -forest.score_samples(X)],      # scikit-learn gives minus the score of the paper
        })

    # ---- how well a flat picture keeps the neighbours ("trustworthiness"), for the PCA picture of data with many inputs ----
    from sklearn.manifold import trustworthiness

    many = json.loads((DATASETS / "many-inputs.json").read_text(encoding="utf-8"))
    pictures = []
    for name, table in many.items():
        X = np.array(table["rows"], dtype=float)
        flat = PCA(n_components=2).fit_transform(X)
        pictures.append({
            "dataset": name,
            "pcaTrustworthiness": {str(k): float(trustworthiness(X, flat, n_neighbors=k)) for k in (5, 10)},
            "pcaShare": float(PCA(n_components=2).fit(X).explained_variance_ratio_.sum()),
        })

    return {"kmeans": kmeans, "hierarchical": hierarchical, "hierarchicalByHand": by_hand, "dbscan": dbscan, "mixtures": mixtures, "pca": pca, "eigen": eigen, "anomaly": anomaly, "pictures": pictures}


def neural():
    """Reference answers for the neural network lessons: values, loss and every gradient, from PyTorch."""
    import torch

    torch.set_default_dtype(torch.float64)
    rows = [[0.5, -1.0], [1.5, 2.0], [-1.0, 0.5], [2.0, -0.5], [0.0, 0.0], [-2.0, -1.5]]
    labels = [1.0, 0.0, 1.0, 0.0, 1.0, 0.0]
    X, y = torch.tensor(rows), torch.tensor(labels)
    activations = {"sigmoid": torch.sigmoid, "tanh": torch.tanh, "relu": torch.relu}

    def run(layers, x, hidden):
        """The forward pass. Returns the sums (z) and the outputs (a) of every layer; the last layer uses the sigmoid."""
        zs, outputs = [], [x]
        for index, (weights, biases) in enumerate(layers):
            z = outputs[-1] @ weights.T + biases
            zs.append(z)
            outputs.append(torch.sigmoid(z) if index == len(layers) - 1 else activations[hidden](z))
        return zs, outputs

    def loss_of(layers, x, target, hidden, decay=0.0):
        chance = run(layers, x, hidden)[1][-1].reshape(-1)
        loss = torch.nn.functional.binary_cross_entropy(chance, target)
        return loss + 0.5 * decay * sum((weights ** 2).sum() for weights, _ in layers)

    def as_lists(layers):
        return [{"weights": weights.detach().tolist(), "biases": biases.detach().tolist()} for weights, biases in layers]

    def gradients(layers, x, target, hidden, decay=0.0):
        for weights, biases in layers:
            weights.grad = None
            biases.grad = None
        loss_of(layers, x, target, hidden, decay).backward()
        return [{"weights": weights.grad.tolist(), "biases": biases.grad.tolist()} for weights, biases in layers]

    cases = []
    rng = np.random.default_rng(41)
    for sizes in ([2, 3, 1], [2, 3, 2, 1]):
        start = [(rng.uniform(-1, 1, size=(sizes[i + 1], sizes[i])).round(2), rng.uniform(-0.5, 0.5, size=sizes[i + 1]).round(2)) for i in range(len(sizes) - 1)]
        for hidden in activations:
            layers = [(torch.tensor(w, requires_grad=True), torch.tensor(b, requires_grad=True)) for w, b in start]
            zs, outputs = run(layers, X[:1], hidden)
            case = {
                "sizes": sizes,
                "hidden": hidden,
                "rows": rows,
                "labels": labels,
                "layers": as_lists(layers),
                "firstRow": {"z": [z[0].tolist() for z in zs], "a": [a[0].tolist() for a in outputs]},
                "chances": run(layers, X, hidden)[1][-1].reshape(-1).tolist(),
                "loss": float(loss_of(layers, X, y, hidden)),
                "meanGradients": gradients(layers, X, y, hidden),
                "meanGradientsWithDecay": gradients(layers, X, y, hidden, decay=0.1),
                "firstRowGradients": gradients(layers, X[:1], y[:1], hidden),
            }
            # 20 steps of plain gradient descent on all the rows, with a learning rate of 0.5
            for _ in range(20):
                grads = gradients(layers, X, y, hidden)
                with torch.no_grad():
                    for (weights, biases), grad in zip(layers, grads):
                        weights -= 0.5 * torch.tensor(grad["weights"])
                        biases -= 0.5 * torch.tensor(grad["biases"])
            case["after20Steps"] = {"layers": as_lists(layers), "loss": float(loss_of(layers, X, y, hidden))}
            cases.append(case)
    return {"networks": cases}


def write(name: str, data: dict) -> None:
    path = FIXTURES / name
    path.write_text(json.dumps(data, indent=1) + "\n", encoding="utf-8")
    print(f"wrote {path}")


if __name__ == "__main__":
    FIXTURES.mkdir(parents=True, exist_ok=True)
    write("linear-regression.json", linear_regression())
    write("optimizers.json", optimizers())
    write("core.json", core())
    write("scaling.json", scaling())
    write("probability.json", probability())
    write("regression.json", regression())
    write("regularized.json", regularized())
    write("classification.json", classification())
    write("trees.json", trees())
    write("unsupervised.json", unsupervised())
    write("neural.json", neural())
