"""The snippets must use the data of the graph and show what the lesson says."""
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[2]


# numbers of the math section
def math_section_numbers(results: dict) -> None:
    scratch, library, pytorch = results["scratch"], results["library"], results["library_pytorch"]
    sigmoid = scratch["sigmoid"]

    # 1. the hidden layer of step 2 as a matrix times a vector: W a + b = (1, 0.5); W has 2 rows (neurons), 2 columns (inputs)
    (W, b), (V, c) = scratch["example"]
    a = np.array([2.0, 1.0])
    assert W.shape == (2, 2) and b.shape == (2,) and V.shape == (1, 2)
    assert (W @ a + b).tolist() == [1 * 2 - 1 * 1 + 0, 0.5 * 2 + 0.5 * 1 - 1] == [1.0, 0.5]
    assert scratch["relu"](W @ a + b).tolist() == [1.0, 0.5]                            # h, as in the table of step 2

    # 2. the output chance and its log loss for the right answer 1 (natural logarithm)
    p = sigmoid(scratch["z_out"])
    assert round(p, 2) == 0.62 and round(p, 4) == 0.6225
    assert round(-np.log(p), 3) == 0.474 == round(-np.log(0.6225), 3)

    # 3. the slopes at z = 2 and at z = 0
    s, t = sigmoid(2.0), np.tanh(2.0)
    assert round(s, 3) == 0.881 and round(1 - s, 3) == 0.119 and round(0.881 * 0.119, 3) == 0.105 == round(s * (1 - s), 3)
    assert round(t, 3) == 0.964 and round(0.964 ** 2, 3) == 0.929 and round(1 - 0.929, 3) == 0.071 == round(1 - t ** 2, 3)
    assert round((np.tanh(2.001) - np.tanh(2.0)) / 0.001, 3) == 0.071                  # a small step agrees
    assert round((sigmoid(2.001) - sigmoid(2.0)) / 0.001, 3) == 0.105
    assert sigmoid(0.0) * (1 - sigmoid(0.0)) == 0.25 and 1 - np.tanh(0.0) ** 2 == 1
    # the middle line of the sigmoid slope: e^-z / (1 + e^-z)^2 is sigma * (1 - sigma)
    for z in np.linspace(-5, 5, 21):
        assert abs(np.exp(-z) / (1 + np.exp(-z)) ** 2 - sigmoid(z) * (1 - sigmoid(z))) < 1e-12
    # ReLU: slope 1 above 0, 0 below 0; at exactly 0 PyTorch (and the site's code, z > 0) uses 0
    zs = torch.tensor([-1.0, 0.0, 2.0], requires_grad=True)
    torch.relu(zs).sum().backward()
    assert zs.grad.tolist() == [0.0, 0.0, 1.0]
    # the step: its slope is 0 wherever it is flat; at 0 it jumps
    assert scratch["step"](np.array([-0.001]))[0] == 0 and scratch["step"](np.array([0.0]))[0] == 1

    # 4. without an activation function, the input (1, 2): h1 = 4, h2 = 0, z = 7, and the single neuron gives 7 too
    x = np.array([1.0, 2.0])
    h = scratch["first_weights"] @ x + scratch["first_biases"]
    assert h.tolist() == [2 * 1 + 2, 1 - 2 + 1] == [4.0, 0.0]
    assert (scratch["second_weights"] @ h + scratch["second_biases"]).tolist() == [4 - 2 * 0 + 3] == [7.0]
    assert (scratch["one_weights"] @ x + scratch["one_bias"]).tolist() == [0 * 1 + 3 * 2 + 1] == [7.0]
    assert scratch["forward"](x, [(scratch["first_weights"], scratch["first_biases"]), (scratch["second_weights"], scratch["second_biases"])], lambda z: z) == 7.0

    # 5. the count (n + 1) * m per layer: 2-4-1 has 12 + 5 = 17, 2-8-8-1 has 24 + 72 + 9 = 105
    def count(sizes):
        return [(n + 1) * m for n, m in zip(sizes, sizes[1:])]
    assert count([2, 4, 1]) == [2 * 4 + 4, 4 * 1 + 1] == [12, 5] and sum(count([2, 4, 1])) == 17
    assert count([2, 8, 8, 1]) == [24, 72, 9] and sum(count([2, 8, 8, 1])) == 105
    inside = library["inside"]                                                         # scikit-learn: (inputs, neurons)
    assert [w.shape for w in inside.coefs_] == [(2, 4), (4, 1)] and [len(b) for b in inside.intercepts_] == [4, 1]
    assert sum(w.size for w in inside.coefs_) + sum(b.size for b in inside.intercepts_) == 17
    assert sum(p.numel() for p in pytorch["model"].parameters()) == 17
    assert pytorch["model"][0].weight.shape == (4, 2)                                  # PyTorch: (neurons, inputs), as W here
    bigger = nn.Sequential(nn.Linear(2, 8), nn.Tanh(), nn.Linear(8, 8), nn.Tanh(), nn.Linear(8, 1))
    assert sum(p.numel() for p in bigger.parameters()) == 105


def check(results: dict) -> None:
    math_section_numbers(results)
    scratch, library, pytorch = results["scratch"], results["library"], results["library_pytorch"]

    # the snippets make the "moons" data of the graph themselves
    saved = json.loads((ROOT / "src" / "data" / "datasets" / "classes.json").read_text(encoding="utf-8"))["moons"]["points"]
    for snippet in (library, pytorch):
        assert np.allclose(snippet["points"], [[p["x"], p["y"]] for p in saved]), "not the moons data of the graph"
        assert snippet["group"].tolist() == [p["label"] for p in saved]

    # the forward pass of the lesson: sums (1, 0.5), output sum 0.5, chance 0.6225 (the same numbers as tests/ml/mlp.test.ts)
    assert abs(scratch["z_out"] - 0.5) < 1e-12
    assert abs(scratch["sigmoid"](scratch["z_out"]) - 0.6224593) < 1e-6

    # the hand-set network solves the four corners
    assert scratch["corner_answers"] == [0, 1, 1, 0]

    # two layers without an activation function are the single line 3 * x2 + 1
    assert scratch["one_weights"].tolist() == [[0.0, 3.0]] and scratch["one_bias"].tolist() == [1.0]

    # scikit-learn: one neuron is not enough for the moons, four are; no activation function is no better than one line
    scores = library["scores"]
    assert max(scores[(1,)]) < 0.9, "one hidden neuron must never separate the moons"
    assert sum(score >= 0.95 for score in scores[(4,)]) >= 4, "four neurons must nearly always be enough"
    assert min(scores[(8, 8)]) >= 0.95
    assert max(library["plain_scores"]) < 0.9

    # PyTorch: the loss falls and the moons are learned
    assert pytorch["losses"][-1] < 0.1 < pytorch["losses"][0]
    assert pytorch["accuracy"] >= 0.95
