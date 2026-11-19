import numpy as np
from sklearn.datasets import make_blobs
from sklearn.naive_bayes import GaussianNB

# ---- 1. The same data as before ----
points, group = make_blobs(n_samples=60, centers=[[-1.2, -1], [1.2, 1]], cluster_std=1.3, random_state=1)
points = (1 + 8 * (points - points.min(axis=0)) / (points.max(axis=0) - points.min(axis=0))).round(3)

# ---- 2. Fit the model ----
model = GaussianNB()                      # "Gaussian": every input is described by a bell curve
model.fit(points, group)

print("share of each group :", model.class_prior_)
print("centres             :", model.theta_.round(2).tolist())           # one row for each group
print("spreads             :", np.sqrt(model.var_).round(2).tolist())    # var_ holds the squared spreads

# ---- 3. Use the model ----
new_points = np.array([[5.0, 5.0], [4.0, 4.0], [2.0, 2.0]])
print()
for p, row, answer in zip(new_points, model.predict_proba(new_points), model.predict(new_points)):
    print(f"point {p}:  chances = {row.round(3)}  ->  group {answer}")

print(f"\naccuracy: {model.score(points, group):.3f}")
