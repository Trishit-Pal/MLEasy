import numpy as np

# ---- 1. Five points on a line (the example of the lesson). Each point starts as its own cluster ----
points = np.array([[1.0, 0.0], [2.0, 0.0], [4.5, 0.0], [8.0, 0.0], [9.2, 0.0]])


def distance_between(cluster_a, cluster_b, linkage):
    """The distance between two clusters. Each cluster is a list of point numbers."""
    distances = [np.linalg.norm(points[i] - points[j]) for i in cluster_a for j in cluster_b]   # every pair, one point from each
    if linkage == "single":
        return min(distances)                # the two closest points
    if linkage == "complete":
        return max(distances)                # the two farthest points
    return sum(distances) / len(distances)   # "average": the mean of all the pairs


def cluster(points, linkage, show=False):
    """Joins the two closest clusters again and again. Returns every join: (cluster, cluster, distance)."""
    clusters = [[i] for i in range(len(points))]             # at the start: every point alone
    joins = []
    while len(clusters) > 1:
        # ---- find the two clusters that are closest to each other ----
        best = None
        for a in range(len(clusters)):
            for b in range(a + 1, len(clusters)):
                distance = distance_between(clusters[a], clusters[b], linkage)
                if best is None or distance < best[2]:
                    best = (a, b, distance)
        a, b, distance = best

        # ---- join them: one cluster with all the points of both ----
        joins.append((clusters[a], clusters[b], distance))
        if show:
            print(f"  join {clusters[a]} and {clusters[b]} at distance {distance:.2f}")
        joined = clusters[a] + clusters[b]
        clusters = [c for i, c in enumerate(clusters) if i not in (a, b)] + [joined]
    return joins


def cut(joins, number_of_points, k):
    """The clusters that are left when we stop k - 1 joins before the end."""
    clusters = [[i] for i in range(number_of_points)]
    for cluster_a, cluster_b, _ in joins[: number_of_points - k]:
        clusters = [c for c in clusters if c != cluster_a and c != cluster_b] + [cluster_a + cluster_b]
    return sorted(sorted(c) for c in clusters)


all_joins = {}
for linkage in ("single", "complete", "average"):
    print(linkage, "linkage")
    all_joins[linkage] = cluster(points, linkage, show=True)

print("\ncut into 3 clusters:", cut(all_joins["single"], 5, 3))
print("cut into 2 clusters:", cut(all_joins["single"], 5, 2))
