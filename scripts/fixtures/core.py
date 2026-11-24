"""Reference numbers for the 'core ideas' lessons: polynomial fits and quality metrics."""
import numpy as np

from .common import floats, load


def polynomial_fits(x_train, y_train, x_test, y_test, ask):
    poly = {}
    for degree in (1, 3, 9):
        coefficients = np.polyfit(x_train, y_train, degree)
        poly[str(degree)] = {
            "predict": floats(np.polyval(coefficients, ask)),
            "trainMse": float(np.mean((np.polyval(coefficients, x_train) - y_train) ** 2)),
            "testMse": float(np.mean((np.polyval(coefficients, x_test) - y_test) ** 2)),
        }
    return poly


def ridge_fits(x_train, y_train, ask):
    from sklearn.linear_model import Ridge
    from sklearn.preprocessing import PolynomialFeatures

    lo, hi = x_train.min(), x_train.max()

    def scaled(v):
        return 2 * (v - lo) / (hi - lo) - 1

    ridge = {}
    for degree, alpha in ((9, 0.1), (5, 10.0)):
        features = PolynomialFeatures(degree, include_bias=False)
        model = Ridge(alpha=alpha).fit(features.fit_transform(scaled(x_train).reshape(-1, 1)), y_train)
        ridge[f"{degree}-{alpha}"] = {
            "degree": degree,
            "ridge": alpha,
            "predict": floats(model.predict(features.transform(scaled(ask).reshape(-1, 1)))),
        }
    return ridge


def classification_metrics(label, score):
    from sklearn import metrics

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
    return classification


def regression_metrics(x_test, y_test):
    from sklearn import metrics

    line_guess = 7.5 * x_test + 3.0   # any fixed line, to have errors to measure
    return {
        "yTrue": floats(y_test),
        "yPred": floats(line_guess),
        "mae": float(metrics.mean_absolute_error(y_test, line_guess)),
        "mse": float(metrics.mean_squared_error(y_test, line_guess)),
        "rmse": float(np.sqrt(metrics.mean_squared_error(y_test, line_guess))),
        "r2": float(metrics.r2_score(y_test, line_guess)),
    }


def core():
    from sklearn import metrics

    points = load("wavy.json")
    x = np.array([p["x"] for p in points])
    y = np.array([p["y"] for p in points])
    x_train, y_train = x[:20], y[:20]
    x_test, y_test = x[20:], y[20:]
    ask = np.array([0.5, 2.5, 4.5])

    poly = polynomial_fits(x_train, y_train, x_test, y_test, ask)
    ridge = ridge_fits(x_train, y_train, ask)

    rows = load("scores.json")
    score = np.array([r["score"] for r in rows])
    label = np.array([r["label"] for r in rows])

    return {
        "ask": floats(ask),
        "poly": poly,
        "ridge": ridge,
        "classification": classification_metrics(label, score),
        "auc": float(metrics.roc_auc_score(label, score)),
        "regression": regression_metrics(x_test, y_test),
    }
