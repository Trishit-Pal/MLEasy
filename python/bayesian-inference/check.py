"""Verify Bayesian updating and Law of Total Probability against SciPy and fixture."""
import json
import math
from pathlib import Path

FIXTURE = Path(__file__).resolve().parents[2] / "tests" / "fixtures" / "experiments.json"


def close(a, b, tol=1e-9):
    return math.isclose(float(a), float(b), rel_tol=tol, abs_tol=tol)


def check(results: dict) -> None:
    ours, lib = results["scratch"], results["library"]
    ref = json.loads(FIXTURE.read_text(encoding="utf-8"))["bayesian"]

    assert close(ours["p_positive"], ref["totalProbability"]["pPositive"])
    assert close(ours["p_disease_given_pos"], ref["totalProbability"]["pDiseaseGivenPositive"])
    assert close(ours["post_mean"], ref["mean"]) and close(lib["post"].mean(), ref["mean"])
    assert close(ours["post_mode"], ref["mode"])
    assert close(lib["flat_mode"], ref["flatMode"])
    assert close(lib["ci_95"][0], ref["ci95"][0]) and close(lib["ci_95"][1], ref["ci95"][1])
    assert abs(ours["ci_low"] - lib["ci_95"][0]) < 0.002
    assert abs(ours["ci_high"] - lib["ci_95"][1]) < 0.002

    assert round(ours["p_positive"], 4) == 0.0680
    assert round(ours["p_disease_given_pos"], 4) == 0.2794
    assert round(ours["post_mean"], 4) == 0.6667
    assert round(ours["post_mode"], 4) == 0.6818
