import numpy as np

# ================= Part 1: a model that predicts a number =================
rng = np.random.default_rng(0)
hours = rng.uniform(0.5, 5, size=30)
score = 10 + 8 * hours + rng.normal(0, 4, size=30)      # the real answers

predicted = 5 * hours + 20                              # the guesses of a line that is not the best one
error = predicted - score                               # one error for every student

mae = np.mean(np.abs(error))                            # average size of the errors
mse = np.mean(error ** 2)                               # average of the squared errors
rmse = np.sqrt(mse)                                     # back to the same units as the score
r2 = 1 - np.sum(error ** 2) / np.sum((score - score.mean()) ** 2)   # compare with "always guess the average"

print("Predicting a number")
print(f"  MAE  = {mae:.3f}")
print(f"  MSE  = {mse:.3f}")
print(f"  RMSE = {rmse:.3f}")
print(f"  R2   = {r2:.3f}")

# ================= Part 2: a model that says yes or no =================
rng = np.random.default_rng(2)
score_no = np.clip(rng.normal(0.35, 0.15, size=20), 0, 1)     # scores the model gave to 20 real "no" examples
score_yes = np.clip(rng.normal(0.65, 0.15, size=20), 0, 1)    # scores it gave to 20 real "yes" examples
scores = np.concatenate([score_no, score_yes])
real = np.concatenate([np.zeros(20), np.ones(20)])            # the real answers: 0 = no, 1 = yes

threshold = 0.5
said_yes = scores >= threshold                                # the model's answer for every example

tp = np.sum(said_yes & (real == 1))      # said yes, really yes
fp = np.sum(said_yes & (real == 0))      # said yes, really no
fn = np.sum(~said_yes & (real == 1))     # said no,  really yes
tn = np.sum(~said_yes & (real == 0))     # said no,  really no

accuracy = (tp + tn) / (tp + fp + fn + tn)
precision = tp / (tp + fp)
recall = tp / (tp + fn)
f1 = 2 * precision * recall / (precision + recall)

print("Saying yes or no, with a threshold of 0.5")
print(f"  true positives = {tp}, false positives = {fp}, false negatives = {fn}, true negatives = {tn}")
print(f"  accuracy  = {accuracy:.3f}")
print(f"  precision = {precision:.3f}")
print(f"  recall    = {recall:.3f}")
print(f"  F1        = {f1:.3f}")
