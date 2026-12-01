"""Checks simulation ranges against exact theory and playground fixtures, and asserts every math-section number."""
import json
import math
from pathlib import Path

FIXTURE = Path(__file__).resolve().parents[2] / "tests" / "fixtures" / "statistics.json"


def close(a, b, tol=1e-9):
    return math.isclose(float(a), float(b), rel_tol=tol, abs_tol=tol)


def same_as_playgrounds(ours: dict) -> None:
    sampling = json.loads(FIXTURE.read_text(encoding="utf-8"))["sampling"]
    skewed = sampling["skewed"]
    assert abs(skewed["mean"] - ours["mu"]) < 0.01
    assert abs(skewed["spread"] - ours["sigma"]) < 0.01
    assert abs(ours["emp_mean"] - ours["mu"]) < 0.02
    assert abs(ours["emp_se"] - ours["se_25"]) / ours["se_25"] < 0.05


# numbers of the math section
def math_section_numbers(results: dict) -> None:
    ours, lib = results["scratch"], results["library"]
    clt_dist = lib["clt_dist"]

    # 1. Standard error: Exp(1) n = 25 and n = 100, fair die n = 25
    assert close(ours["se_25"], 1.0 / math.sqrt(25)) and close(ours["se_25"], 0.2)
    assert close(ours["se_100"], 1.0 / math.sqrt(100)) and close(ours["se_100"], 0.1)
    assert round(math.sqrt(35 / 12), 4) == 1.7078
    assert round(ours["die_se_25"], 4) == 0.3416

    # 2. Standardized sample mean and bell-curve probabilities
    assert close((0.8 - 1.0) / 0.2, -1.0) and close((1.2 - 1.0) / 0.2, 1.0)
    assert close((1.4 - 1.0) / 0.2, 2.0)
    assert round(float(clt_dist.cdf(1.2) - clt_dist.cdf(0.8)), 4) == 0.6827
    assert round(float(clt_dist.sf(1.4)), 4) == 0.0228


def check(results: dict) -> None:
    ours, lib = results["scratch"], results["library"]
    same_as_playgrounds(ours)
    math_section_numbers(results)

    assert abs(ours["flips_10000"].mean() - 0.5) < 0.03
    assert abs(ours["share_within_1se"] - lib["p_within_1se"]) < 0.03
    assert abs(ours["share_above_2se"] - lib["p_above_2se"]) < 0.02
    assert len(lib["stratified"]) == 6 and set(lib["stratified"]["city"].value_counts()) == {2}
    assert len(lib["cluster"]) == 8
