import numpy as np
from sklearn import calibration, metrics

y_true = np.array([0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1])
p_over = np.array([0.02, 0.04, 0.08, 0.15, 0.82, 0.90, 0.12, 0.72, 0.86, 0.94, 0.97, 0.99])
p_calib = 1.0 / (1.0 + np.exp(-np.log(p_over / (1.0 - p_over)) / 2.0))

# ---- ROC AUC stays identical while calibration, Brier and log loss improve ----
auc_over = float(metrics.roc_auc_score(y_true, p_over))
auc_cal = float(metrics.roc_auc_score(y_true, p_calib))
brier_over = float(metrics.brier_score_loss(y_true, p_over))
brier_cal = float(metrics.brier_score_loss(y_true, p_calib))
loss_over = float(metrics.log_loss(y_true, p_over))
loss_cal = float(metrics.log_loss(y_true, p_calib))
prob_true, prob_pred = calibration.calibration_curve(y_true, p_calib, n_bins=3, strategy="uniform")
print(f"ROC AUC: over = {auc_over:.4f}, calib = {auc_cal:.4f}")
print(f"Brier:   over = {brier_over:.4f}, calib = {brier_cal:.4f} | Log loss: over = {loss_over:.4f}, calib = {loss_cal:.4f}")
print(f"calibration_curve (T=2.0): pred = {[round(float(v), 3) for v in prob_pred]}, true = {[round(float(v), 3) for v in prob_true]}")
