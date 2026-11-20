import numpy as np
from sklearn.datasets import make_moons
from sklearn.tree import DecisionTreeClassifier      # the single tree of the last lesson. The forest part is written by hand.

# ---- 1. The data: 60 points to learn from, and 300 fresh points from the same half moons to test on ----
raw, group = make_moons(n_samples=60, noise=0.15, random_state=2)
low, high = raw.min(axis=0), raw.max(axis=0)
points = (1 + 8 * (raw - low) / (high - low)).round(3)                 # both inputs into 1..9
fresh_raw, fresh_group = make_moons(n_samples=300, noise=0.15, random_state=7)
fresh = (1 + 8 * (fresh_raw - low) / (high - low)).round(3)            # moved and stretched in the same way

rng = np.random.default_rng(0)
n = len(points)

# ---- 2. One bootstrap sample: draw n points, and put each one back before the next draw ----
sample = rng.integers(0, n, size=n)
print("a bootstrap sample (the first 12 draws):", sample[:12])
print(f"different points in it: {len(np.unique(sample))} of {n}")


def grow_forest(number_of_trees, inputs_per_question):
    trees, samples = [], []
    for t in range(number_of_trees):
        sample = rng.integers(0, n, size=n)                            # every tree gets its own bootstrap sample
        tree = DecisionTreeClassifier(max_features=inputs_per_question, random_state=t)
        tree.fit(points[sample], group[sample])
        trees.append(tree)
        samples.append(sample)
    return trees, samples


def count_votes(trees, X):
    votes = np.zeros((len(X), 2))
    for tree in trees:
        votes[np.arange(len(X)), tree.predict(X)] += 1                 # one vote per tree, for the group it answers
    return votes


# ---- 3. A random forest: every question may look at 1 randomly chosen input ----
trees, samples = grow_forest(100, inputs_per_question=1)

print("\ntrees   right answers on the 300 fresh points")
accuracy = {}
for m in (1, 5, 25, 100):
    guesses = count_votes(trees[:m], fresh).argmax(axis=1)             # the group with the most votes
    accuracy[m] = np.mean(guesses == fresh_group)
    print(f"{m:5d}   {accuracy[m]:.3f}")

# ---- 4. The out-of-bag score: judge every point only by the trees that never saw it ----
votes = np.zeros((n, 2))
for tree, sample in zip(trees, samples):
    left_out = np.setdiff1d(np.arange(n), sample)                      # the points that are not in this tree's sample
    votes[left_out, tree.predict(points[left_out])] += 1
judged = votes.sum(axis=1) > 0
out_of_bag = np.mean(votes[judged].argmax(axis=1) == group[judged])
print(f"\nout-of-bag score with 100 trees: {out_of_bag:.3f}   (no points had to be kept aside for it)")

# ---- 5. The votes for one new point ----
new_point = np.array([[5.0, 5.0]])
print("votes of the 100 trees for the point (5, 5):", count_votes(trees, new_point)[0].astype(int))
