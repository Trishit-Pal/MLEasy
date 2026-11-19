import numpy as np
from sklearn.datasets import make_blobs      # only used to make the data

# ---- 1. The data: 75 points in three groups (the "Three groups" data of the playground) ----
points, group = make_blobs(n_samples=75, centers=[[-3, -2], [3, -2], [0, 3]], cluster_std=1.4, random_state=5)
points = (1 + 8 * (points - points.min(axis=0)) / (points.max(axis=0) - points.min(axis=0))).round(3)   # both inputs into 1..9

mean, spread = points.mean(axis=0), points.std(axis=0)
X = (points - mean) / spread                 # scaled inputs: gradient descent works much better on them
n, classes = len(X), 3
Y = np.eye(classes)[group]                   # one row for each point, with a 1 in the column of its group ("one-hot")


def softmax(scores):
    """Turns each row of scores into chances that add up to 1."""
    scores = scores - scores.max(axis=1, keepdims=True)      # does not change the result, and avoids huge numbers
    powers = np.exp(scores)
    return powers / powers.sum(axis=1, keepdims=True)


print("softmax of the scores 2, 1, 0:", softmax(np.array([[2.0, 1.0, 0.0]]))[0].round(3))

# ---- 2. Gradient descent ----
W = np.zeros((2, classes))                   # one column of weights for each group
b = np.zeros(classes)                        # one intercept for each group
learning_rate = 1.0
print("\n step    loss   accuracy")
for step in range(3001):
    P = softmax(X @ W + b)                   # the chance of every group, for every point
    if step in (0, 1, 10, 100, 3000):
        loss = -np.mean(np.log(P[np.arange(n), group]))      # -ln(chance given to the right group), averaged
        accuracy = np.mean(P.argmax(axis=1) == group)        # argmax: the group with the highest chance
        print(f"{step:5d}  {loss:.4f}   {accuracy:.3f}")
    error = P - Y                            # predicted chance minus the right answer (1 or 0), for every group
    W -= learning_rate * X.T @ error / n
    b -= learning_rate * error.mean(axis=0)


# ---- 3. Use the model ----
def predict_chances(new_points):
    return softmax((np.asarray(new_points, dtype=float) - mean) / spread @ W + b)


new_points = [[5, 5], [2, 2], [4, 4]]
chances = predict_chances(new_points)
print()
for p, row in zip(new_points, chances):
    print(f"point {p}:  chances = {row.round(3)}  ->  group {row.argmax()}")
