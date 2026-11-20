import numpy as np
from sklearn.cluster import DBSCAN, KMeans
from sklearn.datasets import make_blobs, make_moons
from sklearn.neighbors import NearestNeighbors


def into_graph(X):
    """Moves and stretches both inputs into 1..9, as the playground does."""
    return (1 + 8 * (X - X.min(axis=0)) / (X.max(axis=0) - X.min(axis=0))).round(3)


# ---- 1. The two half moons of the playground ----
moons, moon_of = make_moons(n_samples=100, noise=0.06, random_state=13)
moons = into_graph(moons)

model = DBSCAN(eps=1.1, min_samples=4)        # eps is the radius; min_samples counts the point itself
labels = model.fit_predict(moons)
print("clusters found:", labels.max() + 1, "  points in them:", np.bincount(labels[labels >= 0]), "  noise:", np.sum(labels == -1))
print("core points:", len(model.core_sample_indices_))


def share_right(found):
    share = np.mean(found == moon_of)
    return max(share, 1 - share)              # the cluster numbers 0 and 1 may be swapped


kmeans_labels = KMeans(n_clusters=2, n_init=10, random_state=0).fit_predict(moons)
print(f"points in the right moon: DBSCAN {share_right(labels):.0%}, k-means {share_right(kmeans_labels):.0%}")

# ---- 2. Choosing the radius: the distance from every point to its 3rd closest other point, sorted ----
distances, _ = NearestNeighbors(n_neighbors=4).fit(moons).kneighbors(moons)   # 4 = the point itself and 3 others
third = np.sort(distances[:, 3])
print("\ndistance to the 3rd neighbour:")
for share in (0.25, 0.5, 0.75, 0.9, 1.0):
    print(f"  {share:4.0%} of the points have it within {third[int(share * len(third)) - 1]:.2f}")

# ---- 3. Strange points become noise: two groups and eight points that belong to neither ----
groups, _ = make_blobs(n_samples=72, centers=[[-3, -1], [3, 1.5]], cluster_std=0.9, random_state=16)
strange = np.array([[-6.5, 5.5], [6.5, -5.0], [0.0, 6.0], [0.2, -6.0], [-7.0, -5.5], [7.0, 6.0], [0.0, 0.3], [-6.8, 1.0]])
table = into_graph(np.vstack([groups, strange]))

found = DBSCAN(eps=1.0, min_samples=4).fit_predict(table)
print("\nclusters:", found.max() + 1, "  points in them:", np.bincount(found[found >= 0]))
print("row numbers of the noise points:", np.where(found == -1)[0].tolist(), "  (the strange points are the rows 72 to 79)")
