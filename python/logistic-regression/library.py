import numpy as np
from sklearn.datasets import make_blobs
from sklearn.linear_model import LogisticRegression

# ================= 1. One input: the same pass / fail data as before =================
rng = np.random.default_rng(7)
hours = np.round(rng.uniform(0.5, 9.5, size=24), 1)
chance = 1 / (1 + np.exp(-1.2 * (hours - 5)))
passed = (rng.uniform(size=24) < chance).astype(int)

X = hours.reshape(-1, 1)                                 # one row for each student, one column
# C sets how weak the penalty on big weights is. A very large C means almost no penalty: plain logistic regression.
model = LogisticRegression(C=1e6)
model.fit(X, passed)
print(f"w = {model.coef_[0, 0]:.3f}   b = {model.intercept_[0]:.3f}")

new_students = np.array([[2], [4], [6]])
print("classes   :", model.predict(new_students))                           # 0 or 1 for each new student
print("chances   :", model.predict_proba(new_students)[:, 1].round(3))      # column 1 holds the chance of class 1
print("accuracy  :", round(model.score(X, passed), 3))

# ================= 2. Two inputs: two groups of points that overlap a little =================
points, group = make_blobs(n_samples=60, centers=[[-1.2, -1], [1.2, 1]], cluster_std=1.3, random_state=1)
points = 1 + 8 * (points - points.min(axis=0)) / (points.max(axis=0) - points.min(axis=0))   # move both inputs into 1..9
points = points.round(3)

model2 = LogisticRegression(C=1e6)
model2.fit(points, group)
w1, w2 = model2.coef_[0]
print(f"\nw1 = {w1:.2f}   w2 = {w2:.2f}   b = {model2.intercept_[0]:.2f}")
print("accuracy  :", round(model2.score(points, group), 3))
print("chance of group 1 at the point (5, 5):", round(model2.predict_proba([[5, 5]])[0, 1], 3))

# With the default, C = 1, scikit-learn adds a ridge penalty. The weights get smaller:
default_model = LogisticRegression().fit(points, group)
print(f"with the default penalty:  w1 = {default_model.coef_[0, 0]:.2f}   w2 = {default_model.coef_[0, 1]:.2f}")
