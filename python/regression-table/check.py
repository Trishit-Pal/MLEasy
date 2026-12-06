"""Verify from-scratch OLS regression table against statsmodels OLS and inference fixture."""
import json
import math
from pathlib import Path

FIXTURE = Path(__file__).resolve().parents[2] / "tests" / "fixtures" / "inference.json"


def close(a, b, tol=1e-9):
    return math.isclose(float(a), float(b), rel_tol=tol, abs_tol=tol)


def check(results: dict) -> None:
    ours, lib = results["scratch"], results["library"]
    fit = lib["fit"]
    ref = json.loads(FIXTURE.read_text(encoding="utf-8"))["regressionTable"]

    assert close(ours["intercept"], fit.params[0]) and close(ours["intercept"], ref["intercept"])
    assert close(ours["slope"], fit.params[1]) and close(ours["slope"], ref["slope"])
    assert close(ours["se_intercept"], fit.bse[0]) and close(ours["se_slope"], fit.bse[1])
    assert close(ours["t_intercept"], fit.tvalues[0]) and close(ours["t_slope"], fit.tvalues[1])
    assert close(ours["r_squared"], fit.rsquared) and close(ours["adj_r_squared"], fit.rsquared_adj)
    assert close(ours["f_stat"], fit.fvalue) and close(ours["f_stat"], ours["t_slope"] ** 2)
    assert close(ours["sigma_hat"], math.sqrt(fit.mse_resid))
