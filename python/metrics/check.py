"""Every metric worked out by hand must equal scikit-learn's, and the reference used by the browser graph."""
import json
import math
from pathlib import Path

FIXTURE = Path(__file__).resolve().parents[2] / "tests" / "fixtures" / "core.json"
NAMES = ("mae", "mse", "rmse", "r2", "tp", "fp", "fn", "tn", "accuracy", "precision", "recall", "f1")


def check(results: dict) -> None:
    ours, theirs = results["scratch"], results["library"]
    for name in NAMES:
        assert math.isclose(float(ours[name]), float(theirs[name]), abs_tol=1e-9), f"{name}: {ours[name]} vs scikit-learn {theirs[name]}"

    reference = json.loads(FIXTURE.read_text(encoding="utf-8"))
    at_half = reference["classification"]["0.5"]
    for name in ("tp", "fp", "fn", "tn", "accuracy", "precision", "recall", "f1"):
        assert math.isclose(float(ours[name]), at_half[name], abs_tol=1e-9), f"{name} differs from the graph's reference"
    assert math.isclose(float(theirs["auc"]), reference["auc"], abs_tol=1e-9), "area under the curve differs from the graph's reference"
