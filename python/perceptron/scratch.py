import numpy as np
from sklearn.datasets import make_blobs      # only used to make the data of part 2


def perceptron(points, answers, passes=30, show=False):
    """The perceptron rule. Returns the weights, the bias and the number of mistakes in every pass over the data."""
    weights = np.zeros(points.shape[1])       # one weight for every input, all 0 at the start
    bias = 0.0
    mistakes_per_pass = []
    for number in range(1, passes + 1):
        mistakes = 0
        for x, answer in zip(points, answers):
            total = weights @ x + bias                  # weigh the inputs and add them up
            output = 1 if total >= 0 else 0             # the step: 1 if the sum is 0 or more
            error = answer - output                     # 0 if right, +1 or -1 if wrong
            if error != 0:
                weights = weights + error * x           # move the line towards (or away from) this point
                bias = bias + error
                mistakes += 1
                if show:
                    print(f"  pass {number}: point {x} was wrong -> weights {weights}, bias {bias}")
        mistakes_per_pass.append(mistakes)
        if mistakes == 0:
            break                                       # a whole pass without a mistake: finished
    return weights, bias, mistakes_per_pass


# ---- 1. Four points, by hand (the example of the lesson) ----
small = np.array([[2.0, 1.0], [-1.0, -1.0], [1.0, 2.0], [-2.0, 1.0]])
small_answers = np.array([1, 0, 1, 0])
print("four points:")
weights, bias, mistakes = perceptron(small, small_answers, show=True)
print("weights", weights, " bias", bias, " mistakes in each pass:", mistakes)

# ---- 2. The first data set of the playground: 60 points in two separate groups ----
points, group = make_blobs(n_samples=60, centers=[[-3, -2], [3, 2]], cluster_std=1.0, random_state=0)
points = (1 + 8 * (points - points.min(axis=0)) / (points.max(axis=0) - points.min(axis=0))).round(3)   # both inputs into 1..9

weights, bias, mistakes = perceptron(points, group)
print("\ntwo separate groups:")
print("mistakes in each pass:", mistakes)
print("weights", weights.round(2), " bias", bias)
outputs = (points @ weights + bias >= 0).astype(int)
print("points on the right side of the line:", int(np.sum(outputs == group)), "of", len(points))

# ---- 3. The four corners (XOR): no straight line can separate them ----
corners = np.array([[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0]])
corner_answers = np.array([0, 1, 1, 0])
_, _, corner_mistakes = perceptron(corners, corner_answers)
print("\nfour corners, mistakes in each of 30 passes:", corner_mistakes)
