"""The from-scratch AdaGrad and RMSProp walks must end exactly where PyTorch's do."""
import numpy as np

TOLERANCE = 1e-9


def check(results: dict) -> None:
    scratch, library = results["scratch"], results["library"]
    for name in ("w_adagrad", "w_rmsprop"):
        ours, theirs = scratch[name], library[name].numpy()
        assert np.allclose(ours, theirs, atol=TOLERANCE), f"{name}: from scratch {ours} differs from PyTorch {theirs}"
