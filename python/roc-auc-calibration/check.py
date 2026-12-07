"""Verify Brier score, log loss, ROC AUC and calibration against scikit-learn and fixture."""
import json
import math
from pathlib import Path

FIXTURE = Path(__file__).resolve().parents[2] / "tests" / "fixtures" / "experiments.json"


def close(a, b, tol=1e-9):
    return math.isclose(float(a), float(b), rel_tol=tol, abs_tol=tol)


def check(results: dict) -> None:
    ours, lib = results["scratch"], results["library"]
    ref = json.loads(FIXTURE.read_text(encoding="utf-8"))["rocCalibration"]

    assert close(lib["auc_over"], lib["auc_cal"]) and close(lib["auc_over"], ref["aucOver"])
    assert close(ours["brier_over"], lib["brier_over"]) and close(ours["brier_over"], ref["brierOver"])
    assert close(ours["brier_calib"], lib["brier_cal"]) and close(ours["brier_calib"], ref["brierCalib"])
    assert close(ours["log_loss_over"], lib["loss_over"]) and close(ours["log_loss_over"], ref["logLossOver"])
    assert close(ours["log_loss_calib"], lib["loss_cal"]) and close(ours["log_loss_calib"], ref["logLossCalib"])
    assert ours["log_loss_calib"] < ours["log_loss_over"]
    assert round(ours["prec_50"] * 100, 2) == 94.74
    assert round(ours["prec_01"] * 100, 2) == 15.38
