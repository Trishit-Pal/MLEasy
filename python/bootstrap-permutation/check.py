"""Verify exact permutation p-value and bootstrap agreement against SciPy and inference fixture."""
import json
import math
from pathlib import Path

FIXTURE = Path(__file__).resolve().parents[2] / "tests" / "fixtures" / "inference.json"


def close(a, b, tol=1e-9):
    return math.isclose(float(a), float(b), rel_tol=tol, abs_tol=tol)


def check(results: dict) -> None:
    ours, lib = results["scratch"], results["library"]
    ref = json.loads(FIXTURE.read_text(encoding="utf-8"))["bootstrapPermutation"]

    assert ours["total_splits"] == ref["exactPermutationCount"] == 924
    assert close(ours["obs_diff"], lib["perm"].statistic)
    assert close(ours["obs_diff"], ref["observedDiff"])
    assert close(ours["exact_p"], lib["perm"].pvalue)
    assert close(ours["exact_p"], ref["exactPermutationP"])

    # Monte Carlo bootstrap SE should sit close to SciPy bootstrap SE (same B=1000, different RNG streams)
    assert abs(float(ours["boot_means"].std(ddof=1)) - float(lib["boot_mean"].standard_error)) < 0.25
    assert round(ours["obs_diff"], 4) == 6.6667
    assert round(ours["exact_p"], 4) == 0.0043
