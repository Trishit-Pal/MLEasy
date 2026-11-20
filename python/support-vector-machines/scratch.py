import numpy as np
from sklearn.datasets import make_blobs      # only used to make the data

# ---- 1. The data: 60 points in two groups that overlap a little (the first data set of the playground) ----
points, group = make_blobs(n_samples=60, centers=[[-1.2, -1], [1.2, 1]], cluster_std=1.3, random_state=1)
points = (1 + 8 * (points - points.min(axis=0)) / (points.max(axis=0) - points.min(axis=0))).round(3)   # both inputs into 1..9

side = np.where(group == 1, 1, -1)           # the SVM wants the two groups as +1 and -1
mean = points.mean(axis=0)
X = points - mean                            # centred inputs: the search is much steadier with them

# ---- 2. A linear SVM by small steps downhill ----
# The cost has two parts:   0.5 * (length of w) squared     -> small w means a wide street
#                         + C * (how far points are on the wrong side of their edge of the street)
C = 1.0
w = np.zeros(2)
b = 0.0
print(" step   width of the street   points inside the street or on the wrong side")
for step in range(20001):
    value = side * (X @ w + b)               # 1 or more: the point is on the right side, outside the street
    breaks_rule = value < 1                  # these points are inside the street, or on the wrong side
    if step in (1, 10, 100, 1000, 20000):
        print(f"{step:5d}   {2 / np.linalg.norm(w):19.3f}   {breaks_rule.sum():3d}")
    learning_rate = 0.01 / (1 + step / 1000)                 # smaller and smaller steps
    slope_w = w - C * (side[breaks_rule, None] * X[breaks_rule]).sum(axis=0)
    slope_b = -C * side[breaks_rule].sum()
    w -= learning_rate * slope_w
    b -= learning_rate * slope_b

b = b - w @ mean                             # the same border, written for the inputs as they were

# ---- 3. The result ----
decision = points @ w + b                    # positive: the side of group 1. Negative: the side of group 0.
guesses = (decision > 0).astype(int)
accuracy = np.mean(guesses == group)
street = 2 / np.linalg.norm(w)
near = np.sum(side * decision <= 1.001)      # on the edge, inside the street, or on the wrong side: the support vectors
print(f"\nw = {w.round(3)}   b = {b:.3f}")
print(f"width of the street = {street:.3f}")
print(f"points on the edge, inside the street or on the wrong side = {near}")
print(f"accuracy = {accuracy:.3f}")
