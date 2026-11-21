import numpy as np
from sklearn.datasets import make_blobs      # only used to make the data of part 2


def pca(table):
    """Finds the directions of the biggest spread. Every row of the table is one example."""
    mean = table.mean(axis=0)
    centred = table - mean                                   # 1. move the cloud so that its mean is at zero
    covariance = centred.T @ centred / (len(table) - 1)      # 2. how much each pair of inputs rises and falls together
    spread, directions = np.linalg.eigh(covariance)          # 3. the directions that the covariance matrix only stretches
    order = np.argsort(spread)[::-1]                         # 4. the biggest spread first
    return mean, directions[:, order].T, spread[order]       #    one direction in each row


# =====================================================================================
# Part 1. Four points, small enough to check by hand.
# =====================================================================================
small = np.array([[5.0, 4.0], [4.0, 5.0], [1.0, 2.0], [2.0, 1.0]])

mean, directions, spread = pca(small)
centred = small - mean
print("mean:", mean)
print("covariance matrix:")
print((centred.T @ centred / 3).round(2))
print("spread along the two directions:", spread.round(2))
print("first direction:", directions[0].round(3), "  second direction:", directions[1].round(3))
print("share of the spread along the first direction:", round(spread[0] / spread.sum(), 2))

new_numbers = centred @ directions.T                          # every point as (how far along direction 1, how far along 2)
print("the four points in the new directions:")
print(new_numbers.round(2))

# =====================================================================================
# Part 2. The three long tilted groups of the playground.
# =====================================================================================
round_groups, _ = make_blobs(n_samples=90, centers=[[-3, 3], [0, 0], [3, -3]], cluster_std=1.0, random_state=15)
points = round_groups @ np.array([[1.6, 1.2], [-0.3, 0.35]])
points = (1 + 8 * (points - points.min(axis=0)) / (points.max(axis=0) - points.min(axis=0))).round(3)

mean, directions, spread = pca(points)
angle = np.degrees(np.arctan2(directions[0][1], directions[0][0])) % 180
print("\nmean:", mean.round(2))
print("spread along the two directions:", spread.round(3), "  shares:", (spread / spread.sum()).round(3))
print("first direction:", directions[0].round(3), f"  (an angle of {angle:.1f} degrees)")

# ---- keep only the first direction: one number for every point instead of two ----
one_number = (points - mean) @ directions[0]                  # how far every point lies along the first direction
rebuilt = mean + np.outer(one_number, directions[0])          # back to two numbers: the closest place on the line
error = np.mean(np.sum((points - rebuilt) ** 2, axis=1))
print("first point:", points[0], " -> one number:", one_number[0].round(2), " -> rebuilt:", rebuilt[0].round(2))
print("mean squared distance between the points and their rebuilt copies:", error.round(3))
