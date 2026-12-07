"""Verify information theory scratch math against scipy, sklearn and fixture."""
import json
import math
from pathlib import Path

FIXTURE = Path(__file__).resolve().parents[2] / "tests" / "fixtures" / "advanced.json"


def close(a, b, tol=1e-7):
    return math.isclose(float(a), float(b), rel_tol=tol, abs_tol=tol)


def check(results: dict) -> None:
    ours, lib = results["scratch"], results["library"]
    ref = json.loads(FIXTURE.read_text(encoding="utf-8"))["infoTheory"]

    assert close(ours["h_p"], lib["h_p"]) and close(ours["h_p"], ref["hP"])
    assert close(ours["kl_pq"], lib["kl_pq"]) and close(ours["kl_pq"], ref["klPQ"])
    assert close(ours["kl_qp"], lib["kl_qp"]) and close(ours["kl_qp"], ref["klQP"])
    assert close(ours["mi_bits"], lib["mi_bits"]) and close(ours["mi_bits"], ref["jointMiBits"])
    assert close(ours["u_mi"], lib["u_mi"]) and close(ours["u_mi"], ref["uCurveMiBits"])
    assert close(ours["u_r"], ref["uCurvePearsonR"])
    assert close(ours["h_maxent"], ref["maxentMean2Entropy"])
