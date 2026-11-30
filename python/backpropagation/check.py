"""The by-hand backward pass must agree with PyTorch's automatic one and with the numbers of the lesson."""
import numpy as np
import torch


# numbers of the math section
def math_section_numbers(results: dict) -> None:
    scratch, pytorch = results["scratch"], results["library_pytorch"]

    # 1. the price example of the chain rule: 3 * 2 = 6
    assert 3 * 2 == 6 == 2 * 3

    # 2. the error signal of the output: p - y, from the log loss times the sigmoid slope, both answers
    p = scratch["chance"]
    assert round(p, 3) == 0.622 and round(p - 1, 3) == -0.378 == round(0.622 - 1, 3)
    assert abs((-1 / p) * p * (1 - p) - (p - 1)) < 1e-12 and abs((1 / (1 - p)) * p * (1 - p) - p) < 1e-12
    # the same from a real PyTorch backward: the slope of the loss for the output sum z, for y = 1 and for y = 0
    for y in (1.0, 0.0):
        z = torch.tensor(0.5, dtype=torch.float64, requires_grad=True)
        q = torch.sigmoid(z)
        (-torch.log(q) if y == 1 else -torch.log(1 - q)).backward()
        assert abs(z.grad.item() - (q.item() - y)) < 1e-12
    # with a squared error the slope has the extra factor: 2 (p - y) p (1 - p)
    z = torch.tensor(0.5, dtype=torch.float64, requires_grad=True)
    ((torch.sigmoid(z) - 1) ** 2).backward()
    assert abs(z.grad.item() - 2 * (p - 1) * p * (1 - p)) < 1e-12 and abs(z.grad.item() - (p - 1)) > 0.1

    # 3. the output weights: delta * h, and delta for the bias (hidden outputs 1 and 0.5)
    delta2, a1 = scratch["delta2"], scratch["a1"]
    assert a1.tolist() == [1.0, 0.5]
    assert round(-0.378 * 1, 3) == -0.378 == round(scratch["grad_W2"][0], 3)
    assert round(-0.378 * 0.5, 3) == -0.189 == round(scratch["grad_W2"][1], 3) and round(scratch["grad_b2"], 3) == -0.378
    assert round(pytorch["W2"].grad[1].item(), 3) == -0.189 and round(pytorch["b2"].grad.item(), 3) == -0.378

    # 4. the hidden error signals: v_j * delta_out * slope (ReLU: both sums 1 and 0.5 are positive, slope 1)
    assert scratch["z1"].tolist() == [1.0, 0.5] and scratch["slope"].tolist() == [1.0, 1.0]
    assert round(1 * (-0.378) * 1, 3) == -0.378 == round(scratch["delta1"][0], 3)
    assert round(-2 * -0.3775 * 1, 3) == 0.755 == round(scratch["delta1"][1], 3) and round(-2 * -0.378, 3) == 0.756
    assert round(delta2, 4) == -0.3775

    # 5. the hidden weights: delta_j * x_i; the table, checked against PyTorch's backward (unrounded values)
    table = {"w11": (-0.3775 * 2, -0.755), "w12": (-0.378 * 1, -0.378), "w21": (0.755 * 2, 1.51), "w22": (0.755 * 1, 0.755)}
    for name, (by_hand, shown) in table.items():
        assert round(by_hand, 3 if shown != 1.51 else 2) == shown, name
    torch_grads = pytorch["W1"].grad.numpy()
    assert [round(float(g), 3) for g in torch_grads[0]] == [-0.755, -0.378]
    assert [round(float(g), 2) for g in torch_grads[1]] == [1.51, 0.76] and round(float(torch_grads[1, 1]), 3) == 0.755
    assert [round(float(g), 3) for g in pytorch["b1"].grad.numpy()] == [-0.378, 0.755]
    assert round(2 * 1 * 1 * -0.3775, 3) == -0.755 == round(scratch["grad_W1"][0, 0], 3)

    # 6. the update with the learning rate 0.1, and the new loss
    assert round(1 - 0.1 * -0.755, 2) == 1.08 == round(scratch["W1"][0, 0] - 0.1 * scratch["grad_W1"][0, 0], 2)
    assert round(0.5 - 0.1 * 1.51, 3) == 0.349 == round(scratch["W1"][1, 0] - 0.1 * scratch["grad_W1"][1, 0], 3)
    assert round(scratch["new_loss"], 3) == 0.165 and round(scratch["loss"], 3) == 0.474

    # 8. five sigmoid slopes of at most 0.25 each
    assert round(0.25 ** 5, 3) == 0.001


def check(results: dict) -> None:
    math_section_numbers(results)
    scratch, pytorch = results["scratch"], results["library_pytorch"]

    # the numbers of the lesson (the same as in tests/playgrounds/backpropState.test.ts)
    assert abs(scratch["chance"] - 0.622459) < 1e-6 and abs(scratch["loss"] - 0.474077) < 1e-6
    assert abs(scratch["delta2"] + 0.377541) < 1e-6
    assert np.allclose(scratch["delta1"], [-0.377541, 0.755081], atol=1e-6)
    assert np.allclose(scratch["grad_W1"], [[-0.755081, -0.377541], [1.510163, 0.755081]], atol=1e-6)
    assert np.allclose(scratch["grad_W2"], [-0.377541, -0.188770], atol=1e-6)
    assert abs(scratch["new_loss"] - 0.16509) < 1e-4

    # nudging the first weight gives the same slope as the formula
    assert abs(scratch["by_nudging"] - scratch["grad_W1"][0, 0]) < 1e-6

    # PyTorch's automatic gradients are the same numbers
    assert np.allclose(pytorch["W1"].grad.numpy(), scratch["grad_W1"], atol=1e-6)
    assert np.allclose(pytorch["b1"].grad.numpy(), scratch["grad_b1"], atol=1e-6)
    assert np.allclose(pytorch["W2"].grad.numpy(), scratch["grad_W2"], atol=1e-6)
    assert abs(pytorch["b2"].grad.item() - scratch["grad_b2"]) < 1e-6
    assert abs(pytorch["new_loss"].item() - scratch["new_loss"]) < 1e-5

    # the network trained from scratch separates the moons
    assert scratch["accuracy"] >= 0.95
