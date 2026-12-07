import math
import numpy as np

# ---- 1. Brier score, log loss and 3-bin calibration curve from scratch ----
y_true = np.array([0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1], dtype=float)
p_over = np.array([0.02, 0.04, 0.08, 0.15, 0.82, 0.90, 0.12, 0.72, 0.86, 0.94, 0.97, 0.99])
logits = np.log(p_over / (1.0 - p_over))
p_calib = 1.0 / (1.0 + np.exp(-logits / 2.0))

brier_over = float(np.mean((p_over - y_true) ** 2))
brier_calib = float(np.mean((p_calib - y_true) ** 2))
log_loss_over = float(-np.mean(y_true * np.log(p_over) + (1.0 - y_true) * np.log(1.0 - p_over)))
log_loss_calib = float(-np.mean(y_true * np.log(p_calib) + (1.0 - y_true) * np.log(1.0 - p_calib)))
print(f"overconfident (T=1.0): Brier = {brier_over:.4f}, log loss = {log_loss_over:.4f}")
print(f"calibrated    (T=2.0): Brier = {brier_calib:.4f}, log loss = {log_loss_calib:.4f}")

# ---- 2. Class imbalance: TPR = 90%, FPR = 5% at 50% vs 1% positives ----
tpr, fpr = 0.90, 0.05
prec_50 = (tpr * 0.50) / (tpr * 0.50 + fpr * 0.50)
prec_01 = (tpr * 0.01) / (tpr * 0.01 + fpr * 0.99)
print(f"prevalence 50% -> Precision = {prec_50 * 100:.2f}% | prevalence 1% -> Precision = {prec_01 * 100:.2f}%")
