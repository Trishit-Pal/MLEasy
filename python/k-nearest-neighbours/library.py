import numpy as np
from sklearn.datasets import make_moons
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

# ---- 1. The same data as before ----
points, group = make_moons(n_samples=60, noise=0.15, random_state=2)
points = (1 + 8 * (points - points.min(axis=0)) / (points.max(axis=0) - points.min(axis=0))).round(3)

# ---- 2. Ask about one new point ----
new_point = [[5.0, 5.0]]
answers = {}
for k in (1, 5, 15, 25):
    model = KNeighborsClassifier(n_neighbors=k)
    model.fit(points, group)                          # "fit" only stores the points: there is nothing to learn
    answers[k] = model.predict(new_point)[0]
    chances = model.predict_proba(new_point)[0]       # the share of the votes for each group
    print(f"k = {k:2d}:  group {answers[k]}   share of the votes = {chances.round(2)}")

# ---- 3. The same test as before: 18 points kept aside ----
order = np.random.default_rng(0).permutation(60)
aside, known = order[:18], order[18:]

print("\n  k   accuracy on the 18 points kept aside")
accuracy = {}
for k in (1, 3, 5, 15, 25, 42):
    model = KNeighborsClassifier(n_neighbors=k).fit(points[known], group[known])
    accuracy[k] = model.score(points[aside], group[aside])
    print(f"{k:3d}   {accuracy[k]:.3f}")

# ---- 4. Two useful options ----
by_distance = KNeighborsClassifier(n_neighbors=25, weights="distance").fit(points[known], group[known])
print(f"\nk = 25, closer neighbours count more:  {by_distance.score(points[aside], group[aside]):.3f}")

# In real data the inputs have different units, so scale them first. A pipeline does both steps.
scaled_model = make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=5)).fit(points[known], group[known])
print(f"k = 5, inputs scaled first:            {scaled_model.score(points[aside], group[aside]):.3f}")
