import numpy as np
from sklearn.datasets import make_moons      # only used to make the data

# ---- 1. The data: 60 points in two groups shaped like half moons (the first data set of the playground) ----
points, group = make_moons(n_samples=60, noise=0.15, random_state=2)
points = (1 + 8 * (points - points.min(axis=0)) / (points.max(axis=0) - points.min(axis=0))).round(3)   # both inputs into 1..9


def gini(groups):
    """How mixed a set of points is: 0 if all are of one group, 0.5 if two groups are half and half."""
    if len(groups) == 0:
        return 0.0
    shares = np.bincount(groups, minlength=2) / len(groups)
    return 1 - np.sum(shares ** 2)


def best_question(X, y):
    """Tries every input and every place between two neighbouring values. Returns the question with the biggest gain."""
    best = None
    for feature in range(X.shape[1]):
        values = np.unique(X[:, feature])                     # the different values, sorted
        for threshold in (values[:-1] + values[1:]) / 2:      # half-way between each pair of neighbours
            yes = y[X[:, feature] <= threshold]
            no = y[X[:, feature] > threshold]
            after = (len(yes) * gini(yes) + len(no) * gini(no)) / len(y)     # the two sides, weighted by their size
            gain = gini(y) - after
            if best is None or gain > best[2] + 1e-12:
                best = (feature, threshold, gain)
    return best


def build_tree(X, y, depth, max_depth):
    counts = np.bincount(y, minlength=2)
    question = best_question(X, y) if depth < max_depth and gini(y) > 0 else None
    if question is None:
        return {"answer": counts.argmax(), "counts": counts}  # a leaf: answer with the biggest group
    feature, threshold, gain = question
    yes = X[:, feature] <= threshold
    return {
        "feature": feature, "threshold": threshold, "gain": gain, "counts": counts,
        "yes": build_tree(X[yes], y[yes], depth + 1, max_depth),
        "no": build_tree(X[~yes], y[~yes], depth + 1, max_depth),
    }


def predict(tree, point):
    while "answer" not in tree:                               # walk down until a leaf is reached
        tree = tree["yes"] if point[tree["feature"]] <= tree["threshold"] else tree["no"]
    return tree["answer"]


def show(tree, indent=""):
    if "answer" in tree:
        print(f"{indent}answer: group {tree['answer']}   (points here: {tree['counts']})")
    else:
        print(f"{indent}is x{tree['feature'] + 1} <= {tree['threshold']:.2f} ?   (points here: {tree['counts']}, gain {tree['gain']:.3f})")
        show(tree["yes"], indent + "    yes: ")
        show(tree["no"], indent + "    no:  ")


# ---- 2. A small tree, printed ----
tree = build_tree(points, group, depth=0, max_depth=2)
show(tree)

# ---- 3. Deeper trees get more of the training points right ----
print("\ndepth   right answers on the 60 training points")
accuracy = {}
for max_depth in (0, 1, 2, 3, 8):
    deep_tree = build_tree(points, group, 0, max_depth)
    guesses = np.array([predict(deep_tree, p) for p in points])
    accuracy[max_depth] = np.mean(guesses == group)
    print(f"{max_depth:5d}   {np.sum(guesses == group):2d} of 60   ({accuracy[max_depth]:.3f})")
