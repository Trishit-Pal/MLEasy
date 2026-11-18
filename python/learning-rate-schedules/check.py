"""Gradient descent with each from-scratch schedule must end where PyTorch's schedulers end."""
import numpy as np

TOLERANCE = 1e-6


def check(results: dict) -> None:
    ours = results["scratch"]["final"]
    theirs = results["library"]["final"]
    for name in ("step", "exponential", "cosine"):
        a, b = ours[name], theirs[name][0].numpy()
        assert np.allclose(a, b, atol=TOLERANCE), f"{name}: from scratch {a} differs from PyTorch {b}"
