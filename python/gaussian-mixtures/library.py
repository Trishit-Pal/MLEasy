import numpy as np
from sklearn.cluster import KMeans
from sklearn.mixture import GaussianMixture

# ---- 1. The two long groups of the playground. "made_as" is the group each point was made from ----
rng = np.random.default_rng(17)
long_a = rng.normal(0, 1, size=(50, 2)) * [2.2, 0.35]                 # a long thin group ...
long_b = rng.normal(0, 1, size=(50, 2)) * [2.2, 0.35] + [0, 2.4]      # ... and a second one beside it
turn = np.array([[np.cos(np.pi / 4), np.sin(np.pi / 4)], [-np.sin(np.pi / 4), np.cos(np.pi / 4)]])
points = np.vstack([long_a, long_b]) @ turn                           # both turned by 45 degrees
points = (1 + 8 * (points - points.min(axis=0)) / (points.max(axis=0) - points.min(axis=0))).round(3)
made_as = np.repeat([0, 1], 50)

# ---- 2. A mixture of 2 bells. It starts 5 times and keeps the best run ----
model = GaussianMixture(n_components=2, n_init=5, random_state=0)
model.fit(points)

print("weights:", model.weights_.round(2))
print("middles:", model.means_.round(2).tolist())
print("mean log-likelihood:", round(model.score(points), 3))

# ---- 3. Soft and hard answers for two new points ----
new_points = np.array([[4.7, 5.6], [3.0, 3.0]])
print("\nshares of the points (4.7, 5.6) and (3, 3):")
print(model.predict_proba(new_points).round(2))
print("their groups (the biggest share):", model.predict(new_points))


# ---- 4. Compared with k-means: how many points end up with the others of the group they were made from ----
def share_right(labels):
    right = 0
    for found in np.unique(labels):
        right += np.bincount(made_as[labels == found]).max()     # the biggest "made as" group inside this found group
    return right / len(labels)


kmeans = KMeans(n_clusters=2, n_init=10, random_state=0).fit(points)
print(f"\npoints in the right group: mixture {share_right(model.predict(points)):.0%}, k-means {share_right(kmeans.labels_):.0%}")

# ---- 5. Choosing the number of bells with the BIC: lower is better ----
print("\nbells   mean log-likelihood      BIC")
bic = {}
for k in range(1, 7):
    trial = GaussianMixture(n_components=k, n_init=5, random_state=0).fit(points)
    bic[k] = trial.bic(points)
    print(f"{k:5d}   {trial.score(points):19.3f}   {bic[k]:6.1f}")
