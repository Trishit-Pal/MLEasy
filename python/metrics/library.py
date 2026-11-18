import numpy as np
from sklearn import metrics

# ---- Part 1: predicting a number (the same data and the same line as before) ----
rng = np.random.default_rng(0)
hours = rng.uniform(0.5, 5, size=30)
score = 10 + 8 * hours + rng.normal(0, 4, size=30)
predicted = 5 * hours + 20

mae = metrics.mean_absolute_error(score, predicted)
mse = metrics.mean_squared_error(score, predicted)
rmse = metrics.root_mean_squared_error(score, predicted)
r2 = metrics.r2_score(score, predicted)

print("Predicting a number")
print(f"  MAE  = {mae:.3f}")
print(f"  MSE  = {mse:.3f}")
print(f"  RMSE = {rmse:.3f}")
print(f"  R2   = {r2:.3f}")

# ---- Part 2: saying yes or no (the same scores as before) ----
rng = np.random.default_rng(2)
score_no = np.clip(rng.normal(0.35, 0.15, size=20), 0, 1)
score_yes = np.clip(rng.normal(0.65, 0.15, size=20), 0, 1)
scores = np.concatenate([score_no, score_yes])
real = np.concatenate([np.zeros(20), np.ones(20)])
said_yes = (scores >= 0.5).astype(int)

tn, fp, fn, tp = metrics.confusion_matrix(real, said_yes).ravel()   # note the order scikit-learn uses
accuracy = metrics.accuracy_score(real, said_yes)
precision = metrics.precision_score(real, said_yes)
recall = metrics.recall_score(real, said_yes)
f1 = metrics.f1_score(real, said_yes)
auc = metrics.roc_auc_score(real, scores)       # this one uses the scores, not the yes/no answers

print("Saying yes or no, with a threshold of 0.5")
print(f"  true positives = {tp}, false positives = {fp}, false negatives = {fn}, true negatives = {tn}")
print(f"  accuracy  = {accuracy:.3f}")
print(f"  precision = {precision:.3f}")
print(f"  recall    = {recall:.3f}")
print(f"  F1        = {f1:.3f}")
print(f"  area under the ROC curve = {auc:.3f}")
