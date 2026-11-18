"""The from-scratch curve fits, scikit-learn's, and the reference used by the browser graph must agree."""
import json
import math
from pathlib import Path

FIXTURE = Path(__file__).resolve().parents[2] / "tests" / "fixtures" / "core.json"
RELATIVE_TOLERANCE = 1e-4   # a degree-9 fit is numerically delicate; four matching digits is plenty


def check(results: dict) -> None:
    ours, theirs = results["scratch"]["losses"], results["library"]["losses"]
    reference = json.loads(FIXTURE.read_text(encoding="utf-8"))["poly"]
    for degree in (1, 3, 9):
        for position, name in enumerate(("trainMse", "testMse")):
            a, b, c = ours[degree][position], theirs[degree][position], reference[str(degree)][name]
            assert math.isclose(a, b, rel_tol=RELATIVE_TOLERANCE), f"degree {degree} {name}: scratch {a} vs scikit-learn {b}"
            assert math.isclose(a, c, rel_tol=RELATIVE_TOLERANCE), f"degree {degree} {name}: scratch {a} vs reference {c}"
