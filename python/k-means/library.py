import numpy as np
from sklearn.cluster import KMeans
from sklearn.datasets import make_blobs
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

# ---- 1. The same data as before ----
points, _ = make_blobs(n_samples=90, centers=[[-4, -2], [4, -2], [0, 4]], cluster_std=1.0, random_state=11)
points = (1 + 8 * (points - points.min(axis=0)) / (points.max(axis=0) - points.min(axis=0))).round(3)

# ---- 2. K-means with 3 groups. It starts 10 times by itself and keeps the best run ----
model = KMeans(n_clusters=3, n_init=10, random_state=0)
model.fit(points)

print("centres:", model.cluster_centers_.round(2).tolist())
print("inertia:", round(model.inertia_, 2))
print("points in the groups:", np.bincount(model.labels_))
print("groups for the new points (2, 3) and (5, 8):", model.predict([[2.0, 3.0], [5.0, 8.0]]))

# ---- 3. One start only: sometimes the run gets stuck ----
random_start = [KMeans(n_clusters=3, init="random", n_init=1, random_state=seed).fit(points).inertia_ for seed in range(200)]
careful_start = [KMeans(n_clusters=3, init="k-means++", n_init=1, random_state=seed).fit(points).inertia_ for seed in range(200)]
print("\n200 single runs with a random start : ", sum(value > 100 for value in random_start), "got stuck")
print("200 single runs with a careful start: ", sum(value > 100 for value in careful_start), "got stuck")

# ---- 4. Choosing k: the inertia (look for the elbow) and the silhouette score (higher is better) ----
print("\n k   inertia   silhouette score")
inertias = {}
for k in range(1, 7):
    trial = KMeans(n_clusters=k, n_init=10, random_state=0).fit(points)
    inertias[k] = trial.inertia_
    score = f"{silhouette_score(points, trial.labels_):.2f}" if k > 1 else "   -"       # the score needs at least 2 groups
    print(f"{k:2d}   {trial.inertia_:7.2f}   {score}")

# ---- 5. Scale first: 40 people in two age groups. Their income says nothing about the group ----
rng = np.random.default_rng(3)
age = np.concatenate([rng.normal(25, 3, size=20), rng.normal(60, 3, size=20)])
income = rng.uniform(20000, 80000, size=40)
people = np.column_stack([age, income])
real_group = np.repeat([0, 1], 20)


def share_right(labels):
    share = np.mean(labels == real_group)
    return max(share, 1 - share)              # the group numbers 0 and 1 may be swapped


raw = KMeans(n_clusters=2, n_init=10, random_state=0).fit(people)
scaled = KMeans(n_clusters=2, n_init=10, random_state=0).fit(StandardScaler().fit_transform(people))
print(f"\npeople in the right age group, raw numbers   : {share_right(raw.labels_):.0%}")
print(f"people in the right age group, scaled numbers: {share_right(scaled.labels_):.0%}")
