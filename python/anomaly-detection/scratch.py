import numpy as np
from sklearn.datasets import make_blobs      # only used to make the data of part 2

# =====================================================================================
# Part 1. One input: how many spreads is a value away from the mean?
# =====================================================================================
minutes = np.array([31.0, 29.0, 33.0, 30.0, 28.0, 32.0, 30.0, 31.0, 29.0, 58.0])   # ten trips to work; one was very slow

mean = minutes.mean()
spread = minutes.std(ddof=1)                         # the standard deviation
z = (minutes - mean) / spread                        # the z-score: the distance from the mean in spreads
print("mean:", round(mean, 1), "  spread:", round(spread, 2))
print("z-scores:", z.round(2))
print("values more than 2 spreads from the mean:", minutes[np.abs(z) > 2])

# =====================================================================================
# Part 2. Two inputs: the data of the playground (two groups and eight strange points, rows 72 to 79).
# =====================================================================================
groups, _ = make_blobs(n_samples=72, centers=[[-3, -1], [3, 1.5]], cluster_std=0.9, random_state=16)
strange = np.array([[-6.5, 5.5], [6.5, -5.0], [0.0, 6.0], [0.2, -6.0], [-7.0, -5.5], [7.0, 6.0], [0.0, 0.3], [-6.8, 1.0]])
points = np.vstack([groups, strange])
points = (1 + 8 * (points - points.min(axis=0)) / (points.max(axis=0) - points.min(axis=0))).round(3)

centre = points.mean(axis=0)
difference = points - centre
covariance = difference.T @ difference / (len(points) - 1)                  # the shape of the cloud
distance = np.sqrt(np.sum(difference @ np.linalg.inv(covariance) * difference, axis=1))   # distance from the mean in spreads

strangest = np.argsort(distance)[::-1][:8]           # the row numbers of the 8 biggest distances
print("\nthe 8 strangest rows:", sorted(strangest.tolist()))
print("their distances in spreads:", distance[np.sort(strangest)].round(2))
print("row 78 (a strange point BETWEEN the two groups):", distance[78].round(2), "spreads from the mean")

# =====================================================================================
# Part 3. Isolating a value with random cuts.
# =====================================================================================
values = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 20.0])


def cuts_until_alone(values, target, rng):
    """Cuts the number line at random places until the target value is alone. Returns the number of cuts."""
    left = values.copy()
    cuts = 0
    while len(left) > 1:
        place = rng.uniform(left.min(), left.max())                       # a random place between the smallest and biggest value
        left = left[left < place] if target < place else left[left >= place]   # keep the side with the target
        cuts += 1
    return cuts


rng = np.random.default_rng(0)
print("\nmean number of random cuts until a value is alone (2,000 tries each):")
mean_cuts = {}
for target in (20.0, 5.0, 3.0):
    mean_cuts[target] = np.mean([cuts_until_alone(values, target, rng) for _ in range(2000)])
    print(f"  the value {target:4.0f}: {mean_cuts[target]:.2f} cuts")
