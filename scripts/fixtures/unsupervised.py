"""Reference answers for the unsupervised lessons, on the datasets of clusters.json."""
import numpy as np

from .common import floats, load

LINKAGES = ("single", "complete", "average", "ward")


def points_of(clusters, name):
    return np.array([[p["x"], p["y"]] for p in clusters[name]["points"]])


def kmeans(clusters):
    """k-means from given starting centres (some of the points), run until no point changes its group."""
    from sklearn.cluster import KMeans

    out = []
    for name, start in (("blobs", [0, 1, 2]), ("blobs", [3, 4, 5]), ("uneven", [0, 40, 70]), ("moons", [0, 1]), ("stretched", [0, 30, 60]), ("rings", [0, 1, 2, 3]), ("blobs", [10])):
        X = points_of(clusters, name)
        model = KMeans(n_clusters=len(start), init=X[start], n_init=1, algorithm="lloyd", tol=0, max_iter=300).fit(X)
        out.append({
            "dataset": name,
            "start": start,
            "centres": [[float(a), float(b)] for a, b in model.cluster_centers_],
            "labels": [int(v) for v in model.labels_],
            "inertia": float(model.inertia_),
        })
    return out


def hierarchical(clusters):
    """Hierarchical clustering: every merge, and the groups when the tree is cut into k clusters."""
    from scipy.cluster.hierarchy import fcluster, linkage

    out = []
    for name in ("blobs", "moons", "uneven"):
        X = points_of(clusters, name)
        for method in LINKAGES:
            Z = linkage(X, method=method)
            out.append({
                "dataset": name,
                "linkage": method,
                "distances": floats(Z[:, 2]),
                "sizes": [int(v) for v in Z[:, 3]],
                "cuts": {str(k): [int(v) for v in fcluster(Z, k, criterion="maxclust")] for k in (2, 3, 4)},
            })
    return out


def hierarchical_by_hand():
    from scipy.cluster.hierarchy import linkage

    line = np.array([[1.0, 0.0], [2.0, 0.0], [4.5, 0.0], [8.0, 0.0], [9.2, 0.0]])      # the five points of the lesson's example
    return {method: [floats(row) for row in linkage(line, method=method)] for method in LINKAGES}


def dbscan(clusters):
    """DBSCAN: the cluster of every point (-1 = noise) and which points are core points."""
    from sklearn.cluster import DBSCAN

    out = []
    for name, eps, min_points in (
        ("moons", 0.6, 4), ("moons", 0.3, 4), ("moons", 1.5, 4), ("rings", 0.7, 4), ("rings", 0.7, 8),
        ("blobs", 0.6, 4), ("uneven", 0.4, 4), ("uneven", 0.9, 4), ("withOutliers", 0.8, 5), ("stretched", 0.5, 3),
    ):
        X = points_of(clusters, name)
        model = DBSCAN(eps=eps, min_samples=min_points).fit(X)
        out.append({
            "dataset": name, "eps": eps, "minPoints": min_points,
            "labels": [int(v) for v in model.labels_],
            "core": [int(v) for v in model.core_sample_indices_],
        })
    return out


def mixture_after(X, start, count):
    """A Gaussian mixture after "count" EM rounds, from given starting values.

    Start: equal shares, the given points as means, and round bells with a spread of 1 (the identity matrix).
    """
    import warnings

    from sklearn.exceptions import ConvergenceWarning
    from sklearn.mixture import GaussianMixture

    k = len(start)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)     # the run is stopped on purpose after "count" rounds
        model = GaussianMixture(
            n_components=k, covariance_type="full", tol=0.0, max_iter=count, reg_covar=1e-6,
            weights_init=np.full(k, 1 / k), means_init=X[start], precisions_init=np.array([np.eye(2)] * k),
        ).fit(X)
    return {
        "weights": floats(model.weights_),
        "means": [[float(a), float(b)] for a, b in model.means_],
        "covariances": [[floats(row) for row in matrix] for matrix in model.covariances_],
        "meanLogLikelihood": float(model.score(X)),      # of the finished model, for every point on average
        "responsibilities": [floats(row) for row in model.predict_proba(X[:6])],
    }


def mixtures(clusters):
    out = []
    for name, start in (("stretched", [0, 30, 60]), ("blobs", [0, 1, 2]), ("uneven", [0, 40, 70]), ("moons", [0, 1]), ("blobs", [5]), ("stripes", [0, 50])):
        X = points_of(clusters, name)
        rounds = {str(count): mixture_after(X, start, count) for count in (1, 2, 5, 20, 60)}
        out.append({"dataset": name, "start": start, "rounds": rounds})
    return out


def pca(clusters):
    """PCA: the mean, the directions, and the spread along each direction."""
    from sklearn.decomposition import PCA

    cloud = load("cloud3d.json")
    tables = {name: points_of(clusters, name) for name in ("stretched", "stripes", "blobs", "rings")}
    tables["cloud3d"] = np.array([[p["x"], p["y"], p["z"]] for p in cloud])
    out = []
    for name, X in tables.items():
        model = PCA().fit(X)
        out.append({
            "dataset": name,
            "mean": floats(model.mean_),
            "components": [floats(row) for row in model.components_],
            "variances": floats(model.explained_variance_),
            "ratios": floats(model.explained_variance_ratio_),
            "projected": [floats(row) for row in model.transform(X[:5])],
            "rebuiltFromOne": [floats(row) for row in PCA(n_components=1).fit(X).inverse_transform(PCA(n_components=1).fit_transform(X))[:5]],
        })
    return out


def eigen():
    symmetric = [[[2.0, 1.0], [1.0, 2.0]], [[4.0, 0.0], [0.0, 1.0]], [[3.0, 1.0, 0.5], [1.0, 2.0, 0.2], [0.5, 0.2, 1.0]], [[1.0, 1.0], [1.0, 1.0]], [[5.0, 0.0, 0.0], [0.0, 5.0, 0.0], [0.0, 0.0, 5.0]]]
    out = []
    for matrix in symmetric:
        values, vectors = np.linalg.eigh(np.array(matrix))
        out.append({"matrix": matrix, "values": floats(values[::-1]), "vectors": [floats(vectors[:, i]) for i in range(len(values) - 1, -1, -1)]})
    return out


def anomaly(clusters):
    from sklearn.ensemble import IsolationForest

    out = []
    for name in ("withOutliers", "blobs", "moons", "stripes"):
        X = points_of(clusters, name)
        centred = X - X.mean(axis=0)
        inverse = np.linalg.inv(np.cov(X, rowvar=False))                 # the covariance matrix with n - 1 below the line
        spreads = np.sqrt(np.sum(centred @ inverse * centred, axis=1))   # the distance from the mean, measured in spreads
        forest = IsolationForest(n_estimators=300, max_samples=min(64, len(X)), random_state=0).fit(X)
        out.append({
            "dataset": name,
            "distanceInSpreads": floats(spreads),
            "isolationScore": floats(-forest.score_samples(X)),      # scikit-learn gives minus the score of the paper
        })
    return out


def pictures():
    """How well a flat picture keeps the neighbours ("trustworthiness"), for the PCA picture of data with many inputs."""
    from sklearn.decomposition import PCA
    from sklearn.manifold import trustworthiness

    many = load("many-inputs.json")
    out = []
    for name, table in many.items():
        X = np.array(table["rows"], dtype=float)
        flat = PCA(n_components=2).fit_transform(X)
        out.append({
            "dataset": name,
            "pcaTrustworthiness": {str(k): float(trustworthiness(X, flat, n_neighbors=k)) for k in (5, 10)},
            "pcaShare": float(PCA(n_components=2).fit(X).explained_variance_ratio_.sum()),
        })
    return out


def unsupervised():
    clusters = load("clusters.json")
    # the parts are computed in the order of the keys below (a dict literal runs its values in order)
    return {
        "kmeans": kmeans(clusters),
        "hierarchical": hierarchical(clusters),
        "hierarchicalByHand": hierarchical_by_hand(),
        "dbscan": dbscan(clusters),
        "mixtures": mixtures(clusters),
        "pca": pca(clusters),
        "eigen": eigen(),
        "anomaly": anomaly(clusters),
        "pictures": pictures(),
    }
