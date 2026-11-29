"""The snippets must use the data of the graph and show what the lesson says."""
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[2]


def one_step(optimizer_class, start, gradient, **settings):
    """One step of a PyTorch optimizer on one number whose loss has the given slope."""
    w = torch.tensor([start], dtype=torch.float64, requires_grad=True)
    optimizer = optimizer_class([w], **settings)
    (gradient * w).sum().backward()
    optimizer.step()
    return w.item()


# numbers of the math section
def math_section_numbers(results: dict) -> None:
    pytorch = results["library_pytorch"]

    # 1. weight decay: the penalty 1/2 * lambda * w^2 has the slope lambda * w; the step with w = 2, gradient 0.1, rate 0.5
    lam = 0.01
    assert all(abs(((0.5 * lam * (w + 0.0001) ** 2) - (0.5 * lam * w ** 2)) / 0.0001 - lam * w) < 0.0001 for w in (-3, 0.5, 2))
    assert round(2 - 0.5 * 0.1, 2) == 1.95 and round(0.01 * 2, 2) == 0.02 and round(2 - 0.5 * (0.1 + 0.01 * 2), 2) == 1.94
    assert round(one_step(torch.optim.SGD, 2.0, 0.1, lr=0.5), 2) == 1.95
    assert round(one_step(torch.optim.SGD, 2.0, 0.1, lr=0.5, weight_decay=0.01), 2) == 1.94   # SGD adds lambda * w
    steps = [2.0]
    for _ in range(2):
        steps.append(steps[-1] - 0.5 * 0.01 * steps[-1])
    assert [round(s, 2) for s in steps] == [2.0, 1.99, 1.98]
    assert round(one_step(torch.optim.SGD, 2.0, 0.0, lr=0.5, weight_decay=0.01), 2) == 1.99    # also a bias, gradient 0
    # PyTorch's code gives all parameters, biases included, to SGD with weight_decay
    code = (ROOT / "python" / "training-tricks" / "library_pytorch.py").read_text(encoding="utf-8")
    assert "SGD(model.parameters(), lr=0.5, weight_decay=weight_decay)" in code
    assert [name for name, _ in nn.Linear(2, 8).named_parameters()] == ["weight", "bias"]
    # Adam with weight_decay is not AdamW
    adam = one_step(torch.optim.Adam, 2.0, 0.1, lr=0.1, weight_decay=0.01)
    adamw = one_step(torch.optim.AdamW, 2.0, 0.1, lr=0.1, weight_decay=0.01)
    assert abs(adam - adamw) > 0.001

    # 2. dropout with p = 0.2: kept outputs divided by 0.8; the mean stays the same
    h = np.array([0.5, 0.8, 0.3, 0.6])
    mask = np.array([1, 0, 1, 1])
    assert [round(v, 3) for v in mask * h / (1 - 0.2)] == [0.625, 0, 0.375, 0.75]
    assert round(0.8 * (0.5 / 0.8) + 0.2 * 0, 3) == 0.5
    torch.manual_seed(0)
    drop = nn.Dropout(0.2)                                         # p is the chance to drop
    out = drop(torch.ones(100_000))
    assert set(torch.unique(out).tolist()) == {0.0, 1.25} and abs((out == 0).float().mean().item() - 0.2) < 0.01
    drop.eval()
    assert drop(torch.tensor([0.5, 0.8, 0.3, 0.6])).tolist() == torch.tensor([0.5, 0.8, 0.3, 0.6]).tolist()

    # 4. starting weights: 16 inputs with He; the second hidden layer of the lesson's network (8 inputs, 8 outputs)
    assert round(np.sqrt(2 / 16), 2) == 0.35
    assert round(np.sqrt(2 / 8), 2) == 0.5 and round(np.sqrt(2 / (8 + 8)), 2) == 0.35
    assert round(1 / np.sqrt(8), 2) == 0.35 and round(1 / np.sqrt(8) / np.sqrt(3), 2) == 0.2
    torch.manual_seed(0)
    table = torch.empty(1000, 1000)
    nn.init.kaiming_normal_(table, nonlinearity="relu")
    assert abs(table.std().item() - np.sqrt(2 / 1000)) < 0.0005
    nn.init.xavier_normal_(table)
    assert abs(table.std().item() - np.sqrt(2 / 2000)) < 0.0005
    default = nn.Linear(1000, 1000).weight                         # PyTorch's own start: neither He nor Xavier
    assert default.abs().max().item() <= 1 / np.sqrt(1000) and abs(default.var().item() - 1 / 3000) < 0.00001
    assert nn.Linear(8, 8).weight.abs().max().item() <= 1 / np.sqrt(8)

    # 6. batch normalization of the column (0, 2, 2, 8)
    column = np.array([0.0, 2.0, 2.0, 8.0])
    mean = column.mean()
    variance = ((column - mean) ** 2).mean()                       # divided by n = 4
    assert mean == (0 + 2 + 2 + 8) / 4 == 3 and (column - mean).tolist() == [-3, -1, -1, 5]
    assert ((column - mean) ** 2).tolist() == [9, 1, 1, 25] and variance == 36 / 4 == 9
    scaled = (column - mean) / np.sqrt(variance + 0.00001)
    assert [round(v, 3) for v in scaled] == [-1.0, -0.333, -0.333, 1.667]
    norm = nn.BatchNorm1d(1)
    assert norm.eps == 0.00001 and norm.weight.item() == 1 and norm.bias.item() == 0
    by_torch = norm(torch.tensor(column, dtype=torch.float32).reshape(-1, 1)).flatten()
    assert [round(v, 3) for v in by_torch.tolist()] == [-1.0, -0.333, -0.333, 1.667]
    assert round(2 * scaled[0] + 0.5, 3) == -1.5
    assert ((column - mean) ** 2).sum() / 3 == 12 and abs(norm.running_var.item() - (0.9 * 1 + 0.1 * 12)) < 0.000001
    assert abs(norm.running_mean.item() - 0.1 * 3) < 0.000001


def check(results: dict) -> None:
    math_section_numbers(results)
    library, pytorch = results["library"], results["library_pytorch"]

    # the snippets make the noisy moons of the graph themselves: the first 80 points train, the last 80 are held back
    saved = json.loads((ROOT / "src" / "data" / "datasets" / "noisy-moons.json").read_text(encoding="utf-8"))
    rows = saved["train"] + saved["validation"]
    for snippet in (library, pytorch):
        assert np.allclose(snippet["points"], [[p["x"], p["y"]] for p in rows]), "not the noisy moons of the graph"
        assert list(snippet["group"]) == [p["label"] for p in rows]
    assert len(saved["train"]) == 80 and len(saved["validation"]) == 80

    # scikit-learn: without weight decay the network fits the training points far better than the held-back ones;
    # some weight decay gives a better validation loss; far too much is worse again
    decay = library["decay_results"]
    assert decay[0.0][0] < 0.05 and decay[0.0][1] > 3 * decay[0.0][0]
    best_alpha = min(decay, key=lambda alpha: decay[alpha][1])
    assert 0.0 < best_alpha < 10.0
    assert decay[10.0][0] > decay[1.0][0] > decay[0.1][0]          # more decay, worse fit of the training points

    # early stopping makes fewer passes and ends with a lower validation loss than training to the end
    assert library["early"][-1].n_iter_ < library["patient"][-1].n_iter_
    assert library["early_losses"][1] < library["patient_losses"][1]

    # PyTorch: without tricks the validation loss is far above the training loss; every trick brings it down
    plain = pytorch["results"]["no tricks"]
    assert plain[1] > 2 * plain[0]
    for name in ("weight decay 0.005", "dropout 0.2", "early stopping", "all four together"):
        assert pytorch["results"][name][1] < plain[1], name
    assert pytorch["results"]["early stopping"][2] < 1500
