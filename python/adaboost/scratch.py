import numpy as np
from sklearn.datasets import make_moons
from sklearn.tree import DecisionTreeClassifier      # a tree with one question (a "stump") is the weak model. Boosting is written by hand.

# ---- 1. The data: 60 points in two groups shaped like half moons (the first data set of the playground) ----
points, group = make_moons(n_samples=60, noise=0.15, random_state=2)
points = (1 + 8 * (points - points.min(axis=0)) / (points.max(axis=0) - points.min(axis=0))).round(3)   # both inputs into 1..9

side = np.where(group == 1, 1, -1)                   # the two groups as +1 and -1
n = len(points)
weight = np.full(n, 1 / n)                           # at the start every point has the same weight

stumps, says, errors = [], [], []
total_score = np.zeros(n)                            # the weighted vote of all the stumps so far, for every point

print("round   question        error   say (alpha)   right after this round")
for round_number in range(1, 11):
    # ---- 2. Fit a stump to the weighted points: heavy points matter more ----
    stump = DecisionTreeClassifier(max_depth=1).fit(points, group, sample_weight=weight)
    answer = np.where(stump.predict(points) == 1, 1, -1)
    wrong = answer != side

    # ---- 3. Its error is the total weight of the points it gets wrong ----
    error = weight[wrong].sum()
    say = 0.5 * np.log((1 - error) / error)          # a small error gives a big say in the final vote

    # ---- 4. Make the wrong points heavier and the right ones lighter, then scale the weights to add up to 1 ----
    weight = weight * np.exp(np.where(wrong, say, -say))
    weight = weight / weight.sum()

    # ---- 5. Add the stump to the vote ----
    stumps.append(stump)
    says.append(say)
    errors.append(error)
    total_score += say * answer
    right = np.mean(np.sign(total_score) == side)
    question = f"x{stump.tree_.feature[0] + 1} <= {stump.tree_.threshold[0]:.2f}"
    print(f"{round_number:5d}   {question:12s}   {error:.3f}   {say:11.3f}   {right:.3f}")


def predict(new_points):
    score = sum(say * np.where(stump.predict(new_points) == 1, 1, -1) for stump, say in zip(stumps, says))
    return (score > 0).astype(int)                   # a positive score means group 1


print("\nheaviest point now:", weight.max().round(3), "  lightest:", weight.min().round(4), "  (at the start all were", round(1 / n, 4), ")")
print("the model puts the points (3, 7) and (7, 3) in the groups:", predict(np.array([[3.0, 7.0], [7.0, 3.0]])))
