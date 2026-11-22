"""The by-hand backward pass must agree with PyTorch's automatic one and with the numbers of the lesson."""
import numpy as np


def check(results: dict) -> None:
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
