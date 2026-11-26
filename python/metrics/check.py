"""Every metric worked out by hand must equal scikit-learn's, and the reference used by the browser graph."""
import json
import math
import warnings
from pathlib import Path

from sklearn import metrics
from sklearn.exceptions import UndefinedMetricWarning

FIXTURE = Path(__file__).resolve().parents[2] / "tests" / "fixtures" / "core.json"
NAMES = ("mae", "mse", "rmse", "r2", "tp", "fp", "fn", "tn", "accuracy", "precision", "recall", "f1")


def undefined(score, *args):
    """The value scikit-learn gives for a metric that would divide by zero, and whether it warned."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        value = score(*args)
    return value, any(issubclass(w.category, UndefinedMetricWarning) for w in caught)


# numbers of the math section
def math_section_numbers(results: dict) -> None:
    # Part 1: four real answers and four predictions
    real, predicted = [10, 12, 20, 30], [12, 11, 23, 20]
    errors = [p - r for p, r in zip(predicted, real)]
    assert errors == [2, -1, 3, -10] and [12 - 10, 11 - 12, 23 - 20, 20 - 30] == errors
    # MAE
    assert [abs(e) for e in errors] == [2, 1, 3, 10] and 2 + 1 + 3 + 10 == 16 and 16 / 4 == 4
    assert metrics.mean_absolute_error(real, predicted) == 4
    # MSE
    assert [e ** 2 for e in errors] == [4, 1, 9, 100] and 4 + 1 + 9 + 100 == 114 and 114 / 4 == 28.5
    assert metrics.mean_squared_error(real, predicted) == 28.5
    # RMSE
    assert round(math.sqrt(28.5), 2) == 5.34 == round(metrics.root_mean_squared_error(real, predicted), 2)
    # R squared
    assert 10 + 12 + 20 + 30 == 72 and 72 / 4 == 18
    assert [18 - r for r in real] == [8, 6, -2, -12] and [8 ** 2, 6 ** 2, 2 ** 2, 12 ** 2] == [64, 36, 4, 144]
    assert 64 + 36 + 4 + 144 == 248 and round(114 / 248, 2) == 0.46 and round(1 - 0.46, 2) == 0.54
    assert round(1 - 114 / 248, 2) == 0.54 == round(metrics.r2_score(real, predicted), 2)
    # all real answers the same: r2_score gives 1 for exactly right predictions, 0 otherwise
    assert metrics.r2_score([5, 5, 5], [5, 5, 5]) == 1 and metrics.r2_score([5, 5, 5], [4, 5, 6]) == 0
    # Part 2: the four counts at the threshold 0.50 (the same as the code's)
    scratch = results["scratch"]
    tp, fp, fn, tn = 15, 2, 5, 18
    assert (int(scratch["tp"]), int(scratch["fp"]), int(scratch["fn"]), int(scratch["tn"])) == (tp, fp, fn, tn)
    assert tp + fp + fn + tn == 40 and tp + tn == 33 and 33 / 40 == 0.825 == scratch["accuracy"]
    assert tp + fp == 17 and round(15 / 17, 3) == 0.882 == round(scratch["precision"], 3)
    assert tp + fn == 20 and 15 / 20 == 0.75 == scratch["recall"]
    # F1, and the harmonic mean it comes from
    assert round(2 * 0.882 * 0.75, 3) == 1.323 and round(0.882 + 0.75, 3) == 1.632 and round(1.323 / 1.632, 3) == 0.811
    p, r = 15 / 17, 15 / 20
    assert math.isclose(1 / ((1 / p + 1 / r) / 2), 2 * p * r / (p + r)) and round(scratch["f1"], 3) == 0.811
    assert 1 / 0.02 == 50                                    # a small number has a large "1 divided by it"
    # precision 1 and recall 0.02: the plain mean and F1
    assert (1 + 0.02) / 2 == 0.51 and round(2 * 1 * 0.02, 2) == 0.04 and round(0.04 / 1.02, 3) == 0.039
    # nothing called "yes", or nothing really "yes": scikit-learn gives 0 and warns
    assert undefined(metrics.precision_score, [1, 0, 1], [0, 0, 0]) == (0, True)
    assert undefined(metrics.recall_score, [0, 0, 0], [1, 0, 0]) == (0, True)
    # F1 when nothing is called "yes": 0 (scikit-learn counts 2 TP / (2 TP + FP + FN), so it warns only with no TP, FP or FN)
    assert undefined(metrics.f1_score, [1, 0, 1], [0, 0, 0])[0] == 0 and undefined(metrics.f1_score, [0, 0, 0], [0, 0, 0])[0] == 0


def check(results: dict) -> None:
    math_section_numbers(results)
    ours, theirs = results["scratch"], results["library"]
    for name in NAMES:
        assert math.isclose(float(ours[name]), float(theirs[name]), abs_tol=1e-9), f"{name}: {ours[name]} vs scikit-learn {theirs[name]}"

    reference = json.loads(FIXTURE.read_text(encoding="utf-8"))
    at_half = reference["classification"]["0.5"]
    for name in ("tp", "fp", "fn", "tn", "accuracy", "precision", "recall", "f1"):
        assert math.isclose(float(ours[name]), at_half[name], abs_tol=1e-9), f"{name} differs from the graph's reference"
    assert math.isclose(float(theirs["auc"]), reference["auc"], abs_tol=1e-9), "area under the curve differs from the graph's reference"
