"""Verify Markov chain powers, stationary distribution and Monte Carlo bounds against fixture."""
import json
import math
from pathlib import Path

FIXTURE = Path(__file__).resolve().parents[2] / "tests" / "fixtures" / "experiments.json"


def close(a, b, tol=1e-9):
    return math.isclose(float(a), float(b), rel_tol=tol, abs_tol=tol)


def check(results: dict) -> None:
    ours, lib = results["scratch"], results["library"]
    ref = json.loads(FIXTURE.read_text(encoding="utf-8"))["markov"]

    for a, b in zip(ours["step_1"], ref["step1"]):
        assert close(a, b)
    for a, b in zip(ours["step_5"], ref["step5"]):
        assert close(a, b)
    for a, b in zip(ours["step_20"], ref["step20"]):
        assert close(a, b)
    for a, b in zip(lib["pi_vec"], ref["stationary"]):
        assert close(a, b)

    assert abs(ours["pi_hat"] - math.pi) < 3.0 * ours["se_pi"]
