import numpy as np
from sklearn.covariance import EllipticEnvelope
from sklearn.datasets import make_blobs
from sklearn.ensemble import IsolationForest
from sklearn.neighbors import LocalOutlierFactor

# ---- 1. The data of the playground: two groups (rows 0 to 71) and eight strange points (rows 72 to 79) ----
groups, _ = make_blobs(n_samples=72, centers=[[-3, -1], [3, 1.5]], cluster_std=0.9, random_state=16)
strange = np.array([[-6.5, 5.5], [6.5, -5.0], [0.0, 6.0], [0.2, -6.0], [-7.0, -5.5], [7.0, 6.0], [0.0, 0.3], [-6.8, 1.0]])
points = np.vstack([groups, strange])
points = (1 + 8 * (points - points.min(axis=0)) / (points.max(axis=0) - points.min(axis=0))).round(3)

# ---- 2. Three detectors. Each one is told to flag 10% of the rows (contamination=0.1) ----
detectors = {
    "one bell (EllipticEnvelope)": EllipticEnvelope(contamination=0.1, random_state=0),
    "isolation forest": IsolationForest(n_estimators=100, contamination=0.1, random_state=0),
    "local outlier factor": LocalOutlierFactor(n_neighbors=10, contamination=0.1),
}

flagged = {}
print("detector                       planted points found   flagged rows")
for name, detector in detectors.items():
    answer = detector.fit_predict(points)             # -1 for a strange row, 1 for a normal row
    flagged[name] = np.where(answer == -1)[0]
    found = int(np.sum(flagged[name] >= 72))
    print(f"{name:30s} {found} of 8                 {flagged[name].tolist()}")

# ---- 3. Scores, not only yes or no: the isolation forest's score for three places ----
forest = detectors["isolation forest"]
places = np.array([[3.0, 4.0], [5.0, 5.0], [9.5, 0.5]])                  # inside a group, between the groups, far in a corner
print("\nscore_samples (lower = stranger) for a place in a group, between the groups, and in a corner:")
print(forest.score_samples(places).round(3))
