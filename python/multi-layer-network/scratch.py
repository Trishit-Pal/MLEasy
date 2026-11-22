import numpy as np


def sigmoid(z):
    return 1 / (1 + np.exp(-z))


def relu(z):
    return np.maximum(z, 0)              # 0 for a negative sum, else the sum itself


def step(z):
    return (z >= 0).astype(float)        # 1 if the sum is 0 or more, else 0


def forward(x, layers, activation, show=False):
    """The forward pass. `layers` is a list of (weights, biases), one pair for every layer."""
    a = x
    for number, (weights, biases) in enumerate(layers, start=1):
        z = weights @ a + biases                             # every neuron: weigh its inputs and add them up
        is_last = number == len(layers)
        a = z if is_last else activation(z)                  # hidden neurons use the activation function
        if show:
            print(f"  layer {number}: sums z = {z}, outputs a = {a}")
    return a[0]                                              # the weighted sum of the output neuron


# ---- 1. The example of the lesson: 2 inputs, 2 hidden neurons (ReLU), 1 output ----
example = [
    (np.array([[1.0, -1.0], [0.5, 0.5]]), np.array([0.0, -1.0])),   # hidden layer: one row of weights for each neuron
    (np.array([[1.0, -2.0]]), np.array([0.5])),                     # output neuron
]
print("the forward pass for the input (2, 1):")
z_out = forward(np.array([2.0, 1.0]), example, relu, show=True)
print("chance of group 1:", sigmoid(z_out).round(4))

# ---- 2. Four corners (XOR) with weights set by hand ----
by_hand = [
    (np.array([[1.0, 1.0], [1.0, 1.0]]), np.array([-0.5, -1.5])),   # neuron 1: "at least one input is 1"; neuron 2: "both are 1"
    (np.array([[1.0, -1.0]]), np.array([-0.5])),                    # output: neuron 1 says yes and neuron 2 says no
]
print("\nfour corners:")
corner_answers = []
for corner in [[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0]]:
    hidden = step(by_hand[0][0] @ np.array(corner) + by_hand[0][1])
    answer = int(forward(np.array(corner), by_hand, step) >= 0)
    corner_answers.append(answer)
    print(f"  input {corner}: hidden neurons {hidden} -> answer {answer}")

# ---- 3. Without an activation function, two layers are only one line ----
first_weights, first_biases = np.array([[2.0, 1.0], [1.0, -1.0]]), np.array([0.0, 1.0])
second_weights, second_biases = np.array([[1.0, -2.0]]), np.array([3.0])
one_weights = second_weights @ first_weights               # the two tables of weights multiplied into one
one_bias = second_weights @ first_biases + second_biases
print("\nwithout an activation function:")
print("  the two layers together are one neuron with the weights", one_weights[0], "and the bias", one_bias[0])
for x in (np.array([1.0, 2.0]), np.array([-3.0, 0.5])):
    two_layers = forward(x, [(first_weights, first_biases), (second_weights, second_biases)], lambda z: z)
    print(f"  input {x}: two layers give {two_layers}, the one neuron gives {(one_weights @ x + one_bias)[0]}")
