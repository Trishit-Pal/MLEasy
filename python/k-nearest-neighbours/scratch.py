import numpy as np
from sklearn.datasets import make_moons      # only used to make the data

# ---- 1. The data: 60 points in two groups shaped like half moons (the "Two half moons" data of the playground) ----
points, group = make_moons(n_samples=60, noise=0.15, random_state=2)
points = (1 + 8 * (points - points.min(axis=0)) / (points.max(axis=0) - points.min(axis=0))).round(3)   # both inputs into 1..9


def predict(known_points, known_groups, new_point, k):
    """Asks the k closest known points, and returns the winning group and the votes."""
    differences = known_points - new_point                       # one row for each known point
    distances = np.sqrt((differences ** 2).sum(axis=1))          # straight-line distance to each of them
    nearest = np.argsort(distances)[:k]                          # the positions of the k smallest distances
    votes = np.bincount(known_groups[nearest], minlength=2)      # how many of the k belong to group 0, and to group 1
    return votes.argmax(), votes                                 # argmax: the group with the most votes


# ---- 2. Ask about one new point, with different values of k ----
new_point = np.array([5.0, 5.0])
answers = {}
for k in (1, 5, 15, 25):
    answers[k] = predict(points, group, new_point, k)
    winner, votes = answers[k]
    print(f"k = {k:2d}:  votes = {votes}  ->  group {winner}")

# ---- 3. Which k is best? Keep 18 points aside and count the right answers for them ----
order = np.random.default_rng(0).permutation(60)                 # the numbers 0 to 59 in a random order
aside, known = order[:18], order[18:]

print("\n  k   right answers for the 18 points kept aside")
accuracy = {}
for k in (1, 3, 5, 15, 25, 42):
    right = sum(predict(points[known], group[known], points[i], k)[0] == group[i] for i in aside)
    accuracy[k] = right / len(aside)
    print(f"{k:3d}   {right:2d} of 18   ({accuracy[k]:.3f})")
