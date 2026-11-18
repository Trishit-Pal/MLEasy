"""The from-scratch Adam walk must end exactly where PyTorch's does."""
import numpy as np

TOLERANCE = 1e-9


def check(results: dict) -> None:
    ours = results["scratch"]["w"]
    theirs = results["library"]["w"].detach().numpy()
    assert np.allclose(ours, theirs, atol=TOLERANCE), f"from scratch {ours} differs from PyTorch {theirs}"
