import numpy as np
from sklearn.datasets import make_blobs, make_circles
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC


def into_graph(points):
    """Moves both inputs into the range 1 to 9, as in the playground."""
    return (1 + 8 * (points - points.min(axis=0)) / (points.max(axis=0) - points.min(axis=0))).round(3)


# ================= 1. A straight border: two groups that overlap a little =================
points, group = make_blobs(n_samples=60, centers=[[-1.2, -1], [1.2, 1]], cluster_std=1.3, random_state=1)
points = into_graph(points)

print("    C   support vectors   width of the street   accuracy")
linear_models = {}
for C in (0.01, 1, 100):
    model = SVC(kernel="linear", C=C).fit(points, group)
    linear_models[C] = model
    street = 2 / np.linalg.norm(model.coef_[0])
    print(f"{C:5}   {model.n_support_.sum():15d}   {street:19.3f}   {model.score(points, group):.3f}")

model = linear_models[1]
print(f"\nC = 1:  w = {model.coef_[0].round(3)}   b = {model.intercept_[0]:.3f}")

# ================= 2. A curved border: a ring around a centre =================
ring_points, ring_group = make_circles(n_samples=60, noise=0.08, factor=0.45, random_state=3)
ring_points = into_graph(ring_points)

straight = SVC(kernel="linear", C=1).fit(ring_points, ring_group)
print(f"\nring, straight border:        accuracy = {straight.score(ring_points, ring_group):.3f}")

print("ring, RBF kernel:")
rbf_models = {}
for gamma in (0.01, 1, 10):
    curved = SVC(kernel="rbf", C=1, gamma=gamma).fit(ring_points, ring_group)
    rbf_models[gamma] = curved
    print(f"  gamma = {gamma:5}:  accuracy = {curved.score(ring_points, ring_group):.3f}   support vectors = {curved.n_support_.sum()}")

# ================= 3. In real work: scale the inputs first, and let scikit-learn choose gamma =================
usual = make_pipeline(StandardScaler(), SVC(kernel="rbf", C=1, gamma="scale")).fit(ring_points, ring_group)
print(f"\nscaled inputs, gamma='scale': accuracy = {usual.score(ring_points, ring_group):.3f}")
