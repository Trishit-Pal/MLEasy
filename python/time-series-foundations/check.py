"""Verify time-series ACF and forecast baselines against statsmodels and fixture."""
import json
import math
from pathlib import Path

FIXTURE = Path(__file__).resolve().parents[2] / "tests" / "fixtures" / "advanced.json"


def close(a, b, tol=1e-7):
    return math.isclose(float(a), float(b), rel_tol=tol, abs_tol=tol)


def check(results: dict) -> None:
    ours, lib = results["scratch"], results["library"]
    ref = json.loads(FIXTURE.read_text(encoding="utf-8"))["timeSeries"]

    for a, b, c in zip(ours["acf"], lib["acf_vals"], ref["acf6"]):
        assert close(a, b) and close(a, c)
    assert close(ours["naive_mae"], ref["naiveMae"])
    assert close(ours["ma3_mae"], ref["ma3Mae"])
