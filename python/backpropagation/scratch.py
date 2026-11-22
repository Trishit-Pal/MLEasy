import numpy as np
from sklearn.datasets import make_moons      # only used to make the data of part 3


def sigmoid(z):
    return 1 / (1 + np.exp(-z))


# ---- 1. One training step by hand: the example of the lesson ----
x = np.array([2.0, 1.0])                      # the two inputs
answer = 1.0                                  # the right answer
W1 = np.array([[1.0, -1.0], [0.5, 0.5]])      # hidden layer: one row of weights for each neuron
b1 = np.array([0.0, -1.0])
W2 = np.array([1.0, -2.0])                    # output neuron: one weight for each hidden neuron
b2 = 0.5


def forward(W1, b1, W2, b2):
    z1 = W1 @ x + b1                          # sums of the hidden neurons
    a1 = np.maximum(z1, 0)                    # ReLU
    z2 = W2 @ a1 + b2                         # sum of the output neuron
    chance = sigmoid(z2)
    loss = -np.log(chance) if answer == 1 else -np.log(1 - chance)
    return z1, a1, chance, loss


# forward pass
z1, a1, chance, loss = forward(W1, b1, W2, b2)
print("forward:  z1 =", z1, " a1 =", a1, " chance =", chance.round(4), " loss =", loss.round(4))

# backward pass: from the output back to the inputs
delta2 = chance - answer                      # error signal of the output neuron
grad_W2 = delta2 * a1                         # gradient of a weight = error signal * what came in through it
grad_b2 = delta2
slope = (z1 > 0).astype(float)                # slope of ReLU: 1 for a positive sum, else 0
delta1 = W2 * delta2 * slope                  # error signals of the hidden neurons
grad_W1 = np.outer(delta1, x)                 # every hidden error signal times every input
grad_b1 = delta1
print("backward: delta2 =", delta2.round(4), " delta1 =", delta1.round(4))
print("gradients of W2:", grad_W2.round(4), " of b2:", grad_b2.round(4))
print("gradients of W1:", grad_W1.round(4).tolist(), " of b1:", grad_b1.round(4))

# check one gradient by nudging the weight a little
nudge = 1e-4
W1_up, W1_down = W1.copy(), W1.copy()
W1_up[0, 0] += nudge
W1_down[0, 0] -= nudge
by_nudging = (forward(W1_up, b1, W2, b2)[3] - forward(W1_down, b1, W2, b2)[3]) / (2 * nudge)
print("first weight: gradient", grad_W1[0, 0].round(6), " slope by nudging", by_nudging.round(6))

# update: every number moves against its gradient
rate = 0.1
new_loss = forward(W1 - rate * grad_W1, b1 - rate * grad_b1, W2 - rate * grad_W2, b2 - rate * grad_b2)[3]
print("update:   new W1 =", (W1 - rate * grad_W1).round(4).tolist(), " new loss =", new_loss.round(4))


# ---- 2. The same steps for many examples at once ----
def train(points, answers, hidden=4, rate=1.0, steps=1000, seed=0):
    """A network with one hidden layer of tanh neurons, trained with backpropagation and gradient descent."""
    rng = np.random.default_rng(seed)
    n = len(points)
    W1 = rng.normal(0, 1 / np.sqrt(points.shape[1]), size=(hidden, points.shape[1]))   # small random starting weights
    b1 = np.zeros(hidden)
    W2 = rng.normal(0, 1 / np.sqrt(hidden), size=hidden)
    b2 = 0.0
    for step in range(steps + 1):
        # forward pass for all the examples: every row of A1 belongs to one example
        A1 = np.tanh(points @ W1.T + b1)
        chances = sigmoid(A1 @ W2 + b2)
        if step % 200 == 0:
            losses = -np.log(np.where(answers == 1, chances, 1 - chances))
            print(f"  step {step:4d}: loss {losses.mean():.3f}")
        # backward pass
        delta2 = chances - answers                              # one error signal for each example
        delta1 = np.outer(delta2, W2) * (1 - A1 ** 2)           # the slope of tanh is 1 - tanh squared
        # update with the mean gradient over the examples
        W2 = W2 - rate * (A1.T @ delta2) / n
        b2 = b2 - rate * delta2.mean()
        W1 = W1 - rate * (delta1.T @ points) / n
        b1 = b1 - rate * delta1.mean(axis=0)
    return W1, b1, W2, b2


# ---- 3. Train on the two half moons of the last lesson ----
points, group = make_moons(n_samples=60, noise=0.15, random_state=2)
points = (1 + 8 * (points - points.min(axis=0)) / (points.max(axis=0) - points.min(axis=0))).round(3)
scaled = (points - points.mean(axis=0)) / points.std(axis=0)       # scale the inputs: mean 0, spread 1

print("\ntraining on the two half moons:")
W1_m, b1_m, W2_m, b2_m = train(scaled, group)
answers = (sigmoid(np.tanh(scaled @ W1_m.T + b1_m) @ W2_m + b2_m) >= 0.5).astype(int)
accuracy = (answers == group).mean()
print(f"right on the 60 points: {accuracy:.0%}")
