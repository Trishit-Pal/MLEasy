"""Verify variational inference KL/ELBO calculations against SciPy and fixture."""
import json
import math
from pathlib import Path

FIXTURE = Path(__file__).resolve().parents[2] / "tests" / "fixtures" / "advanced.json"


def close(a, b, tol=1e-7):
    return math.isclose(float(a), float(b), rel_tol=tol, abs_tol=tol)


def check(results: dict) -> None:
    ours, lib = results["scratch"], results["library"]
    ref = json.loads(FIXTURE.read_text(encoding="utf-8"))["variational"]

    assert close(ours["log_z"], ref["logZ"])
    assert close(ours["start_elbo"], ref["start"]["elbo"])
    assert close(lib["opt_mode"].fun, ref["modeSeekingOpt"]["reverseKl"], tol=1e-6)
    assert close(lib["opt_mass"].fun, ref["massCoveringOpt"]["forwardKl"], tol=1e-6)
    assert ours["mode_elbo"] > ours["mass_elbo"]
    assert ours["mass_fwd"] < ours["mode_fwd"]
