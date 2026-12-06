"""Verify Bernoulli and Normal MLE formulas against SciPy and the inference fixture."""
import json
import math
from pathlib import Path

FIXTURE = Path(__file__).resolve().parents[2] / "tests" / "fixtures" / "inference.json"


def close(a, b, tol=1e-6):
    return math.isclose(float(a), float(b), rel_tol=tol, abs_tol=tol)


def check(results: dict) -> None:
    ours, lib = results["scratch"], results["library"]
    ref = json.loads(FIXTURE.read_text(encoding="utf-8"))["mle"]

    # Match scratch and library
    assert close(ours["p_hat"], lib["p_hat_opt"])
    assert close(ours["ll_peak"], lib["ll_opt"])
    assert close(ours["mu_hat"], lib["mu_lib"])
    assert close(ours["sigma_mle"], lib["sigma_lib"])
    assert close(ours["gauss_ll"], lib["gauss_ll_lib"])

    # Match fixture (SciPy reference)
    assert close(ours["p_hat"], ref["bernoulli"]["pHat"], tol=1e-9)
    assert close(ours["ll_fair"], ref["bernoulli"]["logLikelihoods"][1], tol=1e-9)
    assert close(ours["ll_peak"], ref["bernoulli"]["logLikelihoods"][2], tol=1e-9)
    assert close(ours["fisher_info"], ref["bernoulli"]["fisherInfo"], tol=1e-9)
    assert close(ours["se_p_hat"], ref["bernoulli"]["se"], tol=1e-9)
    assert close(ours["mu_hat"], ref["gaussian"]["muHat"], tol=1e-9)
    assert close(ours["sigma_mle"], ref["gaussian"]["sigmaMle"], tol=1e-9)
    assert close(ours["s_unbiased"], ref["gaussian"]["sUnbiased"], tol=1e-9)
    assert close(ours["gauss_ll"], ref["gaussian"]["logLikelihood"], tol=1e-9)

    # Check exact rounded numbers printed in the MDX math steps
    assert round(ours["ll_peak"], 4) == -12.2173
    assert round(ours["ll_fair"], 4) == -13.8629
    assert round(ours["ll_peak"] - ours["ll_fair"], 4) == 1.6457
    assert round(ours["fisher_info"], 4) == 95.2381
    assert round(ours["se_p_hat"], 4) == 0.1025
    assert round(ours["sigma_mle"], 4) == 5.6765
    assert round(ours["s_unbiased"], 4) == 6.0208
    assert round(ours["gauss_ll"], 4) == -28.3974
