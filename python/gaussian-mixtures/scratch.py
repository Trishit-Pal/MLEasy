import numpy as np

# =====================================================================================
# Part 1. One input, by hand: six points and two bells. One E step and one M step.
# =====================================================================================
x = np.array([1.0, 2.0, 3.0, 5.0, 6.0, 7.0])

middle = np.array([2.0, 5.0])        # the two bells start at 2 and at 5
spread = np.array([1.5, 1.5])        # both with a spread (standard deviation) of 1.5
weight = np.array([0.5, 0.5])        # and each with half of the points


def bell_1d(x, middle, spread):
    """The height of a bell curve at x."""
    return np.exp(-0.5 * ((x - middle) / spread) ** 2) / (spread * np.sqrt(2 * np.pi))


# ---- E step: share every point out between the two bells ----
height = np.column_stack([weight[j] * bell_1d(x, middle[j], spread[j]) for j in range(2)])   # weight x height, for each bell
share = height / height.sum(axis=1, keepdims=True)                                            # each row now adds up to 1

print("point   share of bell 1   share of bell 2")
for point, row in zip(x, share):
    print(f"{point:5.0f}   {row[0]:15.2f}   {row[1]:15.2f}")

# ---- M step: fit every bell to its share of the points ----
amount = share.sum(axis=0)                                   # how many points each bell holds, counting shares
weight = amount / len(x)
middle = (share * x[:, None]).sum(axis=0) / amount           # a mean in which every point counts with its share
spread = np.sqrt((share * (x[:, None] - middle) ** 2).sum(axis=0) / amount)

print("\nafter one round:")
print("  points held by each bell:", amount.round(2))
print("  weights:", weight.round(2), "  middles:", middle.round(2), "  spreads:", spread.round(2))

# =====================================================================================
# Part 2. Two inputs: the two long groups of the playground, which lie side by side.
# =====================================================================================
rng = np.random.default_rng(17)
long_a = rng.normal(0, 1, size=(50, 2)) * [2.2, 0.35]                 # a long thin group ...
long_b = rng.normal(0, 1, size=(50, 2)) * [2.2, 0.35] + [0, 2.4]      # ... and a second one beside it
turn = np.array([[np.cos(np.pi / 4), np.sin(np.pi / 4)], [-np.sin(np.pi / 4), np.cos(np.pi / 4)]])
points = np.vstack([long_a, long_b]) @ turn                           # both turned by 45 degrees
points = (1 + 8 * (points - points.min(axis=0)) / (points.max(axis=0) - points.min(axis=0))).round(3)


def bell(points, mean, cov):
    """The height of a bell in two dimensions at every point. cov is its 2 x 2 covariance matrix (its shape)."""
    difference = points - mean
    squared = np.sum(difference @ np.linalg.inv(cov) * difference, axis=1)   # squared distance from the middle, in spreads
    return np.exp(-0.5 * squared) / (2 * np.pi * np.sqrt(np.linalg.det(cov)))


def log_likelihood(points, weights, means, covs):
    """How well the bells describe the points: the mean of log(height of the mixture) over all the points."""
    height = sum(weights[j] * bell(points, means[j], covs[j]) for j in range(len(weights)))
    return np.mean(np.log(height))


def em(points, means, rounds, show=()):
    k, n = len(means), len(points)
    weights = np.full(k, 1 / k)                      # equal weights at the start
    covs = [np.eye(2) for _ in range(k)]             # round bells with a spread of 1 at the start
    for number in range(1, rounds + 1):
        # ---- E step: the share of every point for every bell ----
        height = np.column_stack([weights[j] * bell(points, means[j], covs[j]) for j in range(k)])
        share = height / height.sum(axis=1, keepdims=True)

        # ---- M step: weight, middle and shape of every bell from its share of the points ----
        amount = share.sum(axis=0)
        weights = amount / n
        means = (share.T @ points) / amount[:, None]
        covs = []
        for j in range(k):
            difference = points - means[j]
            covs.append((share[:, j, None] * difference).T @ difference / amount[j] + 1e-6 * np.eye(2))   # a tiny amount keeps the bell from shrinking to nothing

        if number in show:
            print(f"  round {number:2d}: log-likelihood {log_likelihood(points, weights, means, covs):.4f}   weights {weights.round(3)}")
    return weights, means, covs, share


print("\ntwo bells on the two long groups, started on the points 0 and 50")
weights, means, covs, share = em(points, points[[0, 50]], rounds=60, show=(1, 2, 5, 20, 60))
print("middles:", means.round(2).tolist())
print("shape of the first bell (covariance matrix):", covs[0].round(2).tolist())
print("points in each group (biggest share):", np.bincount(share.argmax(axis=1)))
print("points with no share above 90%:", int(np.sum(share.max(axis=1) < 0.9)))
