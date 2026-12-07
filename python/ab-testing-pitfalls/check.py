"""Verify A/B pitfalls peeking inflation and multiple-metrics probability against fixture."""
import json
import math
from pathlib import Path

FIXTURE = Path(__file__).resolve().parents[2] / "tests" / "fixtures" / "experiments.json"


def close(a, b, tol=1e-9):
    return math.isclose(float(a), float(b), rel_tol=tol, abs_tol=tol)


def check(results: dict) -> None:
    ours, lib = results["scratch"], results["library"]
    ref = json.loads(FIXTURE.read_text(encoding="utf-8"))["abTesting"]["multipleMetrics"]

    assert close(ours["expected_wins"], ref["expectedFalseWins"])
    assert close(ours["prob_at_least_one"], ref["anyFalseWinProb"])
    assert ours["naive_false_wins"] / 1000.0 > 0.14
    assert ours["seq_false_wins"] <= ours["naive_false_wins"]
    assert round(ours["prob_at_least_one"] * 100, 2) == 40.13
    assert sum(lib["rej_bonf"]) == 0
