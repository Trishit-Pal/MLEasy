"""Verify A/B sizing and two-proportion inference against statsmodels and fixture."""
import json
import math
from pathlib import Path

FIXTURE = Path(__file__).resolve().parents[2] / "tests" / "fixtures" / "experiments.json"


def close(a, b, tol=1e-7):
    return math.isclose(float(a), float(b), rel_tol=tol, abs_tol=tol)


def check(results: dict) -> None:
    ours, lib = results["scratch"], results["library"]
    ref = json.loads(FIXTURE.read_text(encoding="utf-8"))["abTesting"]

    assert ours["n_per_arm"] == ref["sampleSize"]["nPerArm"] == 3841
    assert close(ours["z_stat"], lib["z_stat"]) and close(ours["z_stat"], ref["experiment"]["zStat"])
    assert close(ours["p_val"], lib["p_val"]) and close(ours["p_val"], ref["experiment"]["pValue"])
    assert close(ours["ci_low"], lib["ci_low"]) and close(ours["ci_high"], lib["ci_high"])
    assert ours["n_half_mde"] > 3.5 * ours["n_per_arm"]
