import numpy as np
from sklearn.datasets import make_moons
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor, export_text

# ================= 1. A tree that sorts into groups =================
points, group = make_moons(n_samples=60, noise=0.15, random_state=2)
points = (1 + 8 * (points - points.min(axis=0)) / (points.max(axis=0) - points.min(axis=0))).round(3)

model = DecisionTreeClassifier(max_depth=2, random_state=0)       # at most 2 questions in a row
model.fit(points, group)
print(export_text(model, feature_names=["x1", "x2"]))             # the tree as text

print("how much each input was used:", model.feature_importances_.round(3))

print("\ndepth   accuracy on the training points")
accuracy = {}
for max_depth in (1, 2, 3, 8):
    deep = DecisionTreeClassifier(max_depth=max_depth, random_state=0).fit(points, group)
    accuracy[max_depth] = deep.score(points, group)
    print(f"{max_depth:5d}   {accuracy[max_depth]:.3f}")

# ---- The honest test: keep some points aside ----
known_X, aside_X, known_y, aside_y = train_test_split(points, group, test_size=0.3, random_state=0)
print("\ndepth   on the known points   on the points kept aside")
for max_depth in (1, 3, 8):
    deep = DecisionTreeClassifier(max_depth=max_depth, random_state=0).fit(known_X, known_y)
    print(f"{max_depth:5d}   {deep.score(known_X, known_y):19.3f}   {deep.score(aside_X, aside_y):.3f}")

# ---- Another way to keep a tree small: every leaf must hold at least 5 points ----
careful = DecisionTreeClassifier(min_samples_leaf=5, random_state=0).fit(points, group)
print(f"\nat least 5 points in every leaf:  {careful.get_n_leaves()} leaves, accuracy {careful.score(points, group):.3f}")

# ================= 2. A tree that predicts a number =================
rng = np.random.default_rng(1)
x = rng.uniform(0, 5, size=40)
y = 20 + 15 * np.sin(1.3 * x) + rng.normal(0, 4, size=40)        # the wavy data of earlier lessons

number_tree = DecisionTreeRegressor(max_depth=2, random_state=0).fit(x.reshape(-1, 1), y)
print("\nA tree for numbers answers with the mean of the points in each leaf:")
print(export_text(number_tree, feature_names=["x"]))
