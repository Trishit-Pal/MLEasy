"""Reference answers for the neural network lessons: values, loss and every gradient, from PyTorch."""
import numpy as np

ROWS = [[0.5, -1.0], [1.5, 2.0], [-1.0, 0.5], [2.0, -0.5], [0.0, 0.0], [-2.0, -1.5]]
LABELS = [1.0, 0.0, 1.0, 0.0, 1.0, 0.0]
HIDDEN = ("sigmoid", "tanh", "relu")   # torch.sigmoid, torch.tanh, torch.relu


def run(layers, x, hidden):
    """The forward pass. Returns the sums (z) and the outputs (a) of every layer; the last layer uses the sigmoid."""
    import torch

    zs, outputs = [], [x]
    for index, (weights, biases) in enumerate(layers):
        z = outputs[-1] @ weights.T + biases
        zs.append(z)
        outputs.append(torch.sigmoid(z) if index == len(layers) - 1 else getattr(torch, hidden)(z))
    return zs, outputs


def loss_of(layers, x, target, hidden, decay=0.0):
    import torch

    chance = run(layers, x, hidden)[1][-1].reshape(-1)
    loss = torch.nn.functional.binary_cross_entropy(chance, target)
    return loss + 0.5 * decay * sum((weights ** 2).sum() for weights, _ in layers)


def as_lists(layers):
    return [{"weights": weights.detach().tolist(), "biases": biases.detach().tolist()} for weights, biases in layers]


def gradients(layers, x, target, hidden, decay=0.0):
    for weights, biases in layers:
        weights.grad = None
        biases.grad = None
    loss_of(layers, x, target, hidden, decay).backward()
    return [{"weights": weights.grad.tolist(), "biases": biases.grad.tolist()} for weights, biases in layers]


def train(layers, X, y, hidden):
    """20 steps of plain gradient descent on all the rows, with a learning rate of 0.5."""
    import torch

    for _ in range(20):
        grads = gradients(layers, X, y, hidden)
        with torch.no_grad():
            for (weights, biases), grad in zip(layers, grads):
                weights -= 0.5 * torch.tensor(grad["weights"])
                biases -= 0.5 * torch.tensor(grad["biases"])


def network(sizes, start, hidden, X, y):
    import torch

    layers = [(torch.tensor(w, requires_grad=True), torch.tensor(b, requires_grad=True)) for w, b in start]
    zs, outputs = run(layers, X[:1], hidden)
    case = {
        "sizes": sizes,
        "hidden": hidden,
        "rows": ROWS,
        "labels": LABELS,
        "layers": as_lists(layers),
        "firstRow": {"z": [z[0].tolist() for z in zs], "a": [a[0].tolist() for a in outputs]},
        "chances": run(layers, X, hidden)[1][-1].reshape(-1).tolist(),
        "loss": float(loss_of(layers, X, y, hidden)),
        "meanGradients": gradients(layers, X, y, hidden),
        "meanGradientsWithDecay": gradients(layers, X, y, hidden, decay=0.1),
        "firstRowGradients": gradients(layers, X[:1], y[:1], hidden),
    }
    train(layers, X, y, hidden)
    case["after20Steps"] = {"layers": as_lists(layers), "loss": float(loss_of(layers, X, y, hidden))}
    return case


def neural():
    import torch

    torch.set_default_dtype(torch.float64)
    X, y = torch.tensor(ROWS), torch.tensor(LABELS)
    cases = []
    rng = np.random.default_rng(41)
    for sizes in ([2, 3, 1], [2, 3, 2, 1]):
        start = [(rng.uniform(-1, 1, size=(sizes[i + 1], sizes[i])).round(2), rng.uniform(-0.5, 0.5, size=sizes[i + 1]).round(2)) for i in range(len(sizes) - 1)]
        for hidden in HIDDEN:
            cases.append(network(sizes, start, hidden, X, y))
    return {"networks": cases}
