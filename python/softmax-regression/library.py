import numpy as np
from sklearn.datasets import make_blobs
from sklearn.linear_model import LogisticRegression

# ---- 1. The same data as before: 75 points in three groups ----
points, group = make_blobs(n_samples=75, centers=[[-3, -2], [3, -2], [0, 3]], cluster_std=1.4, random_state=5)
points = (1 + 8 * (points - points.min(axis=0)) / (points.max(axis=0) - points.min(axis=0))).round(3)

# ---- 2. The same class as for two groups. With three groups it uses softmax by itself. ----
model = LogisticRegression(C=1e6, max_iter=10_000)      # a very large C: almost no penalty, as in our own code
model.fit(points, group)

print("groups the model knows:", model.classes_)
print("shape of the weights  :", model.coef_.shape, "(one row for each group, one column for each input)")
print("accuracy              :", round(model.score(points, group), 3))

new_points = [[5, 5], [2, 2], [4, 4]]
chances = model.predict_proba(new_points)                # one column for each group
print()
for p, row, answer in zip(new_points, chances, model.predict(new_points)):
    print(f"point {p}:  chances = {row.round(3)}  ->  group {answer}")
