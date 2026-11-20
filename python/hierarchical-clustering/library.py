import numpy as np
from scipy.cluster.hierarchy import fcluster, linkage
from sklearn.cluster import AgglomerativeClustering
from sklearn.datasets import make_blobs, make_moons


def into_graph(X):
    """Moves and stretches both inputs into 1..9, as the playground does."""
    return (1 + 8 * (X - X.min(axis=0)) / (X.max(axis=0) - X.min(axis=0))).round(3)


# ---- 1. The data of the playground: three round groups, and two half moons ----
blobs = into_graph(make_blobs(n_samples=90, centers=[[-4, -2], [4, -2], [0, 4]], cluster_std=1.0, random_state=11)[0])
moons, moon_of = make_moons(n_samples=100, noise=0.06, random_state=13)
moons = into_graph(moons)

# ---- 2. SciPy builds the whole tree of joins ----
tree = linkage(blobs, method="average")              # one row for every join: cluster, cluster, distance, size
print("the tree has", len(tree), "joins for", len(blobs), "points")
print("the last 4 joins (cluster, cluster, distance, size):")
print(tree[-4:].round(2))

groups = fcluster(tree, t=3, criterion="maxclust")   # cut the tree so that 3 clusters are left
print("points in the 3 clusters:", np.bincount(groups)[1:])

# ---- 3. The same with scikit-learn, which gives the clusters directly ----
model = AgglomerativeClustering(n_clusters=3, linkage="average")
labels = model.fit_predict(blobs)
print("scikit-learn, points in the 3 clusters:", np.bincount(labels))

# ---- 4. The linkage matters: two half moons, cut into 2 clusters ----
print("\nlinkage     points in the 2 clusters   moons found")
found = {}
for method in ("single", "complete", "average", "ward"):
    labels = AgglomerativeClustering(n_clusters=2, linkage=method).fit_predict(moons)
    share = np.mean(labels == moon_of)
    found[method] = max(share, 1 - share)            # the cluster numbers 0 and 1 may be swapped
    print(f"{method:10s}  {str(np.bincount(labels)):24s}   {found[method]:.0%}")
