"""Verify Welch t-test, Mann-Whitney U and 2x2 chi-square against SciPy, statsmodels and fixture."""
import json
import math
from pathlib import Path

FIXTURE = Path(__file__).resolve().parents[2] / "tests" / "fixtures" / "inference.json"


def close(a, b, tol=1e-9):
    return math.isclose(float(a), float(b), rel_tol=tol, abs_tol=tol)


def check(results: dict) -> None:
    ours, lib = results["scratch"], results["library"]
    ref = json.loads(FIXTURE.read_text(encoding="utf-8"))["hypothesisTests"]

    assert close(ours["t_welch"], lib["res_t"].statistic) and close(ours["t_welch"], lib["t_sm"])
    assert close(ours["t_welch"], ref["welchTwoSample"]["t"])
    assert close(ours["df_welch"], lib["res_t"].df) and close(ours["df_welch"], ref["welchTwoSample"]["df"])

    assert close(ours["u_a"], lib["mw"].statistic) and close(ours["u_a"], ref["mannWhitney"]["u"])
    assert close(ours["chi2_stat"], lib["chi2_res"].statistic) and close(ours["chi2_stat"], ref["chiSquare2x2"]["chi2"])

    assert round(ours["t_welch"], 4) == 4.5290
    assert round(ours["df_welch"], 4) == 8.8195
    assert round(lib["res_t"].pvalue, 4) == 0.0015
    assert round(ours["chi2_stat"], 4) == 7.2727
    assert round(lib["chi2_res"].pvalue, 4) == 0.0070
