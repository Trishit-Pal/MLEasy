import numpy as np
from sklearn.datasets import make_blobs      # only used to make the data

# ---- 1. The data: 90 points in three round groups (the first data set of the playground). No labels are kept ----
points, _ = make_blobs(n_samples=90, centers=[[-4, -2], [4, -2], [0, 4]], cluster_std=1.0, random_state=11)
points = (1 + 8 * (points - points.min(axis=0)) / (points.max(axis=0) - points.min(axis=0))).round(3)   # both inputs into 1..9


def k_means(points, start_centres, show=False):
    """Repeats two moves until no point changes its group. Returns the centres, the groups and the inertia."""
    centres = start_centres.copy()
    k = len(centres)
    group = None

    for step in range(1, 31):
        # ---- move 1: give every point to its closest centre ----
        distance = np.zeros((len(points), k))
        for j in range(k):
            distance[:, j] = np.sum((points - centres[j]) ** 2, axis=1)   # squared distance of every point to centre j
        new_group = distance.argmin(axis=1)                               # the number of the closest centre

        if group is not None and np.array_equal(new_group, group):
            break                                                         # nothing changed: finished
        group = new_group

        # ---- move 2: move every centre to the middle (the mean) of its points ----
        for j in range(k):
            if np.any(group == j):                                        # a centre without points stays where it is
                centres[j] = points[group == j].mean(axis=0)

        if show:
            inertia = sum(np.sum((points[group == j] - centres[j]) ** 2) for j in range(k))
            print(f"  step {step}: inertia {inertia:7.2f}   points in the groups: {np.bincount(group, minlength=k)}")

    inertia = sum(np.sum((points[group == j] - centres[j]) ** 2) for j in range(k))
    return centres, group, inertia


# ---- 2. A lucky start: the first random start of the playground (the points number 52, 87 and 39) ----
print("start from the points 52, 87 and 39")
centres, group, inertia = k_means(points, points[[52, 87, 39]], show=True)
print("centres:", centres.round(2).tolist())
print("inertia:", round(inertia, 2))

# ---- 3. An unlucky start: two of the three starting centres lie in the same group ----
print("\nstart from the points 87, 62 and 47")
bad_centres, bad_group, bad_inertia = k_means(points, points[[87, 62, 47]], show=True)
print("inertia:", round(bad_inertia, 2))

# ---- 4. The usual cure: start many times and keep the best run ----
rng = np.random.default_rng(0)
print("\n k   best inertia of 20 random starts")
best_inertia = {}
for k in range(1, 7):
    runs = [k_means(points, points[rng.choice(len(points), size=k, replace=False)])[2] for _ in range(20)]
    best_inertia[k] = min(runs)
    print(f"{k:2d}   {best_inertia[k]:8.2f}")
