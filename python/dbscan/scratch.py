import numpy as np
from sklearn.datasets import make_moons      # only used to make the data

# ---- 1. The data: 100 points in two half moons (the first data set of the playground). No labels are kept ----
points, _ = make_moons(n_samples=100, noise=0.06, random_state=13)
points = (1 + 8 * (points - points.min(axis=0)) / (points.max(axis=0) - points.min(axis=0))).round(3)   # both inputs into 1..9

NOISE = -1


def dbscan(points, radius, min_points):
    """Returns the cluster of every point (-1 for noise) and which points are core points."""
    n = len(points)

    # ---- for every point: the numbers of the points within the radius (the point itself is one of them) ----
    neighbours = []
    for i in range(n):
        distance = np.sqrt(np.sum((points - points[i]) ** 2, axis=1))
        neighbours.append(np.where(distance <= radius)[0])

    is_core = np.array([len(found) >= min_points for found in neighbours])     # enough points around it

    cluster = np.full(n, NOISE)
    number_of_clusters = 0
    for start in range(n):
        if not is_core[start] or cluster[start] != NOISE:
            continue                                   # only a core point without a cluster starts a new cluster
        cluster[start] = number_of_clusters
        to_visit = [start]
        while to_visit:
            current = to_visit.pop(0)
            for other in neighbours[current]:          # every point within the radius of a core point joins
                if cluster[other] == NOISE:
                    cluster[other] = number_of_clusters
                    if is_core[other]:
                        to_visit.append(other)         # a core point passes the cluster on; a border point does not
        number_of_clusters += 1
    return cluster, is_core


print("radius   clusters   points in the clusters                 core   border   noise")
results = {}
for radius in (0.5, 0.7, 1.1, 1.4):
    cluster, is_core = dbscan(points, radius, min_points=4)
    results[radius] = (cluster, is_core)
    sizes = np.bincount(cluster[cluster != NOISE]) if np.any(cluster != NOISE) else np.array([], dtype=int)
    border = np.sum(~is_core & (cluster != NOISE))
    print(f"{radius:6.1f}   {len(sizes):8d}   {str(sizes.tolist()):36s}  {is_core.sum():5d}   {border:6d}   {np.sum(cluster == NOISE):5d}")
