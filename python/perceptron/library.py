import numpy as np
from sklearn.datasets import make_blobs
from sklearn.linear_model import LogisticRegression, Perceptron

# ---- 1. The same two separate groups as before ----
points, group = make_blobs(n_samples=60, centers=[[-3, -2], [3, 2]], cluster_std=1.0, random_state=0)
points = (1 + 8 * (points - points.min(axis=0)) / (points.max(axis=0) - points.min(axis=0))).round(3)

# ---- 2. The perceptron of scikit-learn ----
model = Perceptron(random_state=0)
model.fit(points, group)

print("weights:", model.coef_[0].round(2), " bias:", model.intercept_.round(2))
print("passes over the data:", model.n_iter_)
print("share of the points on the right side:", model.score(points, group))
print("groups for the points (2, 5) and (8, 5):", model.predict([[2.0, 5.0], [8.0, 5.0]]))

# ---- 3. Logistic regression draws a line too, but it also gives a chance ----
smooth = LogisticRegression().fit(points, group)
print("\nlogistic regression, chance of group 1 for (2, 5), (5, 5) and (8, 5):", smooth.predict_proba([[2.0, 5.0], [5.0, 5.0], [8.0, 5.0]])[:, 1].round(2))

# ---- 4. The four corners (XOR): one neuron cannot do it ----
corners = np.array([[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0]])
corner_answers = np.array([0, 1, 1, 0])
stuck = Perceptron(max_iter=1000, tol=None, random_state=0).fit(corners, corner_answers)
print("\nfour corners: right for", int(stuck.score(corners, corner_answers) * 4), "of 4 points after 1000 passes")
