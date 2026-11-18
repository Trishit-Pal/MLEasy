"""Checks that the from-scratch code, scikit-learn and the browser graph all agree."""
import json
from pathlib import Path

TOLERANCE = 1e-3
FIXTURE = Path(__file__).resolve().parents[2] / "tests" / "fixtures" / "linear-regression.json"


def check(results: dict) -> None:
    """`results` maps each snippet's file name to the variables it left behind."""
    scratch, library = results["scratch"], results["library"]
    model = library["model"]
    assert abs(scratch["w"] - model.coef_[0]) < TOLERANCE, "from-scratch slope differs from scikit-learn"
    assert abs(scratch["b"] - model.intercept_) < TOLERANCE, "from-scratch intercept differs from scikit-learn"

    # the browser graph is tested against this same file, so all three agree
    exact = json.loads(FIXTURE.read_text(encoding="utf-8"))["exact"]
    assert abs(scratch["w"] - exact["w"]) < TOLERANCE, "slope differs from the reference used by the graph"
    assert abs(scratch["b"] - exact["b"]) < TOLERANCE, "intercept differs from the reference used by the graph"
