import numpy as np
from sklearn.datasets import make_moons
from sklearn.ensemble import AdaBoostClassifier
from sklearn.tree import DecisionTreeClassifier

# ---- 1. The same data as before ----
points, group = make_moons(n_samples=60, noise=0.15, random_state=2)
points = (1 + 8 * (points - points.min(axis=0)) / (points.max(axis=0) - points.min(axis=0))).round(3)

# ---- 2. AdaBoost with 10 stumps ----
stump = DecisionTreeClassifier(max_depth=1)                       # the weak model: a tree with one question
model = AdaBoostClassifier(stump, n_estimators=10, random_state=0)
model.fit(points, group)

print("errors of the 10 stumps  :", model.estimator_errors_.round(3))
print("weights of the 10 stumps :", model.estimator_weights_.round(3))
print("right after each round   :", np.array(list(model.staged_score(points, group))).round(3))

# ---- 3. More rounds ----
print("\nrounds   accuracy on the training points")
accuracy = {}
for rounds in (1, 5, 10, 20, 50):
    bigger = AdaBoostClassifier(stump, n_estimators=rounds, random_state=0).fit(points, group)
    accuracy[rounds] = bigger.score(points, group)
    print(f"{rounds:6d}   {accuracy[rounds]:.3f}")

# ---- 4. A smaller step: every stump gets only a part of its say ----
slow = AdaBoostClassifier(stump, n_estimators=10, learning_rate=0.5, random_state=0).fit(points, group)
print(f"\n10 rounds with learning_rate=0.5: accuracy {slow.score(points, group):.3f}")
print("groups for the points (3, 7) and (7, 3):", model.predict([[3.0, 7.0], [7.0, 3.0]]))
