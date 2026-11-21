"""The t-SNE examples must use the data of the graph and show what the lesson says."""
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]


def check(results: dict) -> None:
    scratch, library = results["scratch"], results["library"]

    # the snippets make the data of the graph themselves
    saved = json.loads((ROOT / "src" / "data" / "datasets" / "many-inputs.json").read_text(encoding="utf-8"))
    assert np.allclose(scratch["table"], saved["groups8"]["rows"]) and scratch["made_as"].tolist() == saved["groups8"]["truth"], "not the 8-input data of the graph"
    assert np.array_equal(library["pictures"], saved["digits"]["rows"]) and library["digit_of"].tolist() == saved["digits"]["truth"], "not the digits of the graph"

    # the neighbour shares of the by-hand version: the same both ways, adding up to 1
    shares = scratch["neighbour_shares"](scratch["table"], 30)
    assert np.allclose(shares, shares.T) and abs(shares.sum() - 1) < 1e-9

    # the PCA picture keeps the neighbours exactly as well as in the reference that the browser is tested against
    reference = json.loads((ROOT / "tests" / "fixtures" / "unsupervised.json").read_text(encoding="utf-8"))["pictures"]
    digits_reference = next(case for case in reference if case["dataset"] == "digits")
    from sklearn.manifold import trustworthiness
    assert abs(trustworthiness(library["pictures"], library["flat_pca"], n_neighbors=10) - digits_reference["pcaTrustworthiness"]["10"]) < 1e-9

    # what the lesson says
    assert scratch["same_group"] > 0.95, "the three groups should stay together in the by-hand picture"
    assert trustworthiness(library["pictures"], library["flat_tsne"], n_neighbors=10) > digits_reference["pcaTrustworthiness"]["10"] + 0.04
    assert not np.allclose(library["places"][0], library["places"][1], atol=0.5), "two starts should give different pictures"
