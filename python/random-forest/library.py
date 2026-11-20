import numpy as np
from sklearn.datasets import make_moons
from sklearn.ensemble import BaggingClassifier, RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier

# ---- 1. The same data as before: 60 points to learn from, 300 fresh points to test on ----
raw, group = make_moons(n_samples=60, noise=0.15, random_state=2)
low, high = raw.min(axis=0), raw.max(axis=0)
points = (1 + 8 * (raw - low) / (high - low)).round(3)
fresh_raw, fresh_group = make_moons(n_samples=300, noise=0.15, random_state=7)
fresh = (1 + 8 * (fresh_raw - low) / (high - low)).round(3)

# ---- 2. Three models ----
single = DecisionTreeClassifier(random_state=0)
bagging = BaggingClassifier(DecisionTreeClassifier(), n_estimators=100, random_state=0)       # 100 trees, bootstrap samples
forest = RandomForestClassifier(n_estimators=100, max_features=1, oob_score=True, random_state=0)   # also: 1 random input per question

print("model            right on the 60 known points   right on the 300 fresh points")
scores = {}
for name, model in (("one tree", single), ("bagging", bagging), ("random forest", forest)):
    model.fit(points, group)
    scores[name] = model.score(fresh, fresh_group)
    print(f"{name:15s}  {model.score(points, group):28.3f}   {scores[name]:.3f}")

# ---- 3. What a forest can tell you ----
print(f"\nout-of-bag score of the forest: {forest.oob_score_:.3f}")
print("how much each input was used  :", forest.feature_importances_.round(3))
print("share of the votes at (5, 5)  :", forest.predict_proba([[5.0, 5.0]])[0].round(2))
print("number of trees               :", len(forest.estimators_))
