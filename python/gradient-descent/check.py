"""The from-scratch gradient descent and PyTorch's must end at the same place."""
import numpy as np

TOLERANCE = 1e-9


def check(results: dict) -> None:
    ours = results["scratch"]["w"]
    theirs = results["library"]["w"].detach().numpy()
    assert np.allclose(ours, theirs, atol=TOLERANCE), f"from scratch {ours} differs from PyTorch {theirs}"
