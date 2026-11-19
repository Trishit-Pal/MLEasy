import numpy as np
from sklearn.datasets import make_blobs      # only used to make the data

# ---- 1. The data: 60 points in two groups that overlap a little (the first data set of the playground) ----
points, group = make_blobs(n_samples=60, centers=[[-1.2, -1], [1.2, 1]], cluster_std=1.3, random_state=1)
points = (1 + 8 * (points - points.min(axis=0)) / (points.max(axis=0) - points.min(axis=0))).round(3)   # both inputs into 1..9

# ---- 2. "Training": three small things for each group ----
groups = np.unique(group)                                        # the group numbers: 0 and 1
share = np.array([np.mean(group == g) for g in groups])          # which share of the points belongs to the group
centre = np.array([points[group == g].mean(axis=0) for g in groups])    # the average of each input, per group
spread = np.array([points[group == g].std(axis=0) for g in groups])     # the spread of each input, per group

for g in groups:
    print(f"group {g}:  share = {share[g]:.2f}   centre = {centre[g].round(2)}   spread = {spread[g].round(2)}")


def bell_curve(x, mean, sd):
    """How well the value x fits a bell curve with this mean and this spread."""
    return np.exp(-0.5 * ((x - mean) / sd) ** 2) / (sd * np.sqrt(2 * np.pi))


def predict_chances(new_point):
    scores = []
    for g in groups:
        fit = bell_curve(new_point, centre[g], spread[g])        # one number for each of the two inputs
        scores.append(share[g] * fit[0] * fit[1])                # the "naive" step: simply multiply them
    scores = np.array(scores)
    return scores / scores.sum()                                 # divide by the sum, so that the chances add up to 1


# ---- 3. Use the model ----
print()
new_points = np.array([[5.0, 5.0], [4.0, 4.0], [2.0, 2.0]])
chances = np.array([predict_chances(p) for p in new_points])
for p, row in zip(new_points, chances):
    print(f"point {p}:  chances = {row.round(3)}  ->  group {row.argmax()}")

guesses = np.array([predict_chances(p).argmax() for p in points])
accuracy = np.mean(guesses == group)
print(f"\nRight for {np.sum(guesses == group)} of {len(group)} points (accuracy {accuracy:.3f})")
