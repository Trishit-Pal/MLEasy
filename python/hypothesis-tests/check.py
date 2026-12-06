"""Verify z-test, statistical power and Benjamini-Hochberg against SciPy, statsmodels and fixture."""
import json
import math
from pathlib import Path

FIXTURE = Path(__file__).resolve().parents[2] / "tests" / "fixtures" / "inference.json"


def close(a, b, tol=1e-7):
    return math.isclose(float(a), float(b), rel_tol=tol, abs_tol=tol)


def check(results: dict) -> None:
    ours, lib = results["scratch"], results["library"]
    ref = json.loads(FIXTURE.read_text(encoding="utf-8"))["hypothesisTests"]

    assert close(ours["z_stat"], ref["zTest"]["z"])
    assert close(ours["p_z"], lib["p_scipy"]) and close(ours["p_z"], ref["zTest"]["pValue"])
    assert close(ours["power_z"], lib["power_scipy"]) and close(ours["power_z"], ref["zTest"]["power"])

    for a, b, c in zip(ours["bh_adj"], lib["bh_scipy"], ref["benjaminiHochberg"]["adjusted"]):
        assert close(a, b, tol=1e-9) and close(a, c, tol=1e-9)

    assert round(ours["p_z"], 4) == 0.0455
    assert round(ours["power_z"], 4) == 0.5160
    assert [round(q, 4) for q in ours["bh_adj"][:5]] == [0.0080, 0.0320, 0.0400, 0.0784, 0.0784]
