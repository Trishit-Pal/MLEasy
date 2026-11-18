"""The from-scratch five folds and scikit-learn's cross_val_score use the same folds, so they must agree."""
import numpy as np

TOLERANCE = 1e-9


def check(results: dict) -> None:
    ours = np.array(results["scratch"]["fold_losses"])
    theirs = np.array(results["library"]["fold_losses"])
    assert np.allclose(ours, theirs, atol=TOLERANCE), f"fold losses differ: scratch {ours} vs scikit-learn {theirs}"
