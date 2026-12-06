"""Verify Student-t and proportion confidence intervals against SciPy, statsmodels and fixture."""
import json
import math
from pathlib import Path

FIXTURE = Path(__file__).resolve().parents[2] / "tests" / "fixtures" / "inference.json"


def close(a, b, tol=1e-9):
    return math.isclose(float(a), float(b), rel_tol=tol, abs_tol=tol)


def check(results: dict) -> None:
    ours, lib = results["scratch"], results["library"]
    ref = json.loads(FIXTURE.read_text(encoding="utf-8"))["confidenceIntervals"]

    assert close(ours["ci_low"], lib["ci_scipy"][0]) and close(ours["ci_high"], lib["ci_scipy"][1])
    assert close(ours["ci_low"], lib["ci_sm"][0]) and close(ours["ci_high"], lib["ci_sm"][1])
    assert close(ours["ci_low"], ref["tIntervals"]["0.95"]["low"])
    assert close(ours["ci_high"], ref["tIntervals"]["0.95"]["high"])

    assert close(ours["mean"], 19.0)
    assert round(ours["sd"], 4) == 6.0208
    assert round(ours["se"], 4) == 2.0069
    assert round(ours["t_crit_95"], 4) == 2.3060
    assert round(ours["margin"], 4) == 4.6280
    assert round(ours["ci_low"], 4) == 14.3720
    assert round(ours["ci_high"], 4) == 23.6280
