"""The t-SNE examples must use the data of the graph and show what the lesson says."""
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]


# numbers of the math section
def math_section_numbers(results: dict) -> None:
    from sklearn.manifold import TSNE
    from sklearn.manifold._utils import _binary_search_perplexity
    # 1. three rows at the distances 1, 2 and 3 with the width 1
    d = np.array([1.0, 2.0, 3.0])
    heights = np.exp(-d ** 2 / 2)
    assert heights.round(3).tolist() == [0.607, 0.135, 0.011] and round(heights.sum(), 3) == 0.753
    shares = heights / heights.sum()
    assert round(0.607 / 0.753, 2) == 0.81 and shares.round(2).tolist() == [0.81, 0.18, 0.01]
    # p_ij: the two shares averaged and divided by the number of rows (the lesson's code and scikit-learn)
    table = results["scratch"]["table"][:12]
    sq = ((table[:, None] - table[None]) ** 2).sum(axis=2)
    conditional = _binary_search_perplexity(sq.astype(np.float32), 5.0, 0)
    joint = (conditional + conditional.T) / (2 * len(table))
    from sklearn.manifold._t_sne import _joint_probabilities
    from scipy.spatial.distance import squareform
    assert np.allclose(squareform(_joint_probabilities(sq, 5.0, 0)), joint, atol=1e-6)
    # perplexity: 2 to the power of the entropy in bits; an even split over 4 rows gives 4
    assert -4 * (1 / 4) * np.log2(1 / 4) == 2 and np.log2(1 / 4) == -2 and 2 ** 2 == 4
    entropy = -(shares * np.log2(shares)).sum()
    assert round(entropy, 2) == 0.79 and round(2 ** entropy, 1) == 1.7
    # scikit-learn and the lesson's code use ln and e to the entropy: the same number
    assert abs(np.exp(-(shares * np.log(shares)).sum()) - 2 ** entropy) < 1e-12
    row = conditional[0][np.arange(len(table)) != 0]
    assert abs(2 ** -(row * np.log2(row)).sum() - 5) < 0.001, "the searched widths give the perplexity asked for"
    # 2. the curve of the picture against the bell
    assert [round(np.exp(-x ** 2), 4) for x in (0, 1, 2, 3)] == [1, 0.3679, 0.0183, 0.0001]
    assert [round(np.exp(-x ** 2), 2) for x in (0, 1, 2)] == [1, 0.37, 0.02]
    assert [round(1 / (1 + x ** 2), 1) for x in (0, 1, 2, 3)] == [1, 0.5, 0.2, 0.1] and 1 / (1 + 2 ** 2) == 1 / 5 == 0.2
    assert round(0.2 / np.exp(-4), 0) == 11
    # q_ij of three points at 0, 1 and 3: every pair counts twice in the sum, as in the lesson's code
    y = np.array([[0.0, 0.0], [1.0, 0.0], [3.0, 0.0]])
    closeness = 1 / (1 + ((y[:, None] - y[None]) ** 2).sum(axis=2))
    np.fill_diagonal(closeness, 0)
    q = closeness / closeness.sum()                                     # the lesson's code (t_sne in scratch.py)
    assert [closeness[0, 1], round(closeness[0, 2], 10), closeness[1, 2]] == [0.5, 0.1, 0.2]
    assert round(closeness.sum(), 10) == round(2 * (0.5 + 0.1 + 0.2), 10) == 1.6
    assert q[0, 1] == 0.5 / 1.6 and round(q[0, 1], 2) == 0.31 and round(q.sum(), 10) == 1
    from scipy.spatial.distance import pdist
    top = 1 / (1 + pdist(y, "sqeuclidean"))
    assert np.isclose((top / (2 * top.sum()))[0], q[0, 1]), "scikit-learn's Q: dist / (2 * sum(dist))"
    # Barnes-Hut uses only the nearest min(n - 1, 3 * perplexity + 1) rows: 91 for the default perplexity 30
    assert min(len(results["library"]["pictures"]) - 1, int(3.0 * TSNE().get_params()["perplexity"] + 1)) == 91
    # 3. the cost of two pairs
    assert round(0.01 / 0.001, 10) == 10 and round(0.01 * np.log(10), 3) == 0.023
    assert round(0.001 * np.log(0.1), 4) == -0.0023
    p, q = np.array([0.5, 0.3, 0.2]), np.array([0.5, 0.3, 0.2])
    assert (p * np.log(p / q)).sum() == 0
    q2 = np.array([0.2, 0.3, 0.5])
    assert (p * np.log(p / q2)).sum() > 0 and (p * np.log(p / q2))[2] < 0, "the total is positive, one pair is negative"
    # 4. scikit-learn's defaults: exaggeration 12 for 250 iterations, the approximate Barnes-Hut method
    defaults = TSNE().get_params()
    assert defaults["early_exaggeration"] == 12 and defaults["method"] == "barnes_hut" and TSNE._EXPLORATION_MAX_ITER == 250


def check(results: dict) -> None:
    math_section_numbers(results)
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

    umap_run = results["umap_example"]
    assert np.array_equal(umap_run["pictures"], library["pictures"]), "UMAP must run on the same 150 digits"
    assert umap_run["flat_umap"].shape == (150, 2) and np.isfinite(umap_run["flat_umap"]).all()
    assert umap_run["new_places"].shape == (3, 2) and np.isfinite(umap_run["new_places"]).all()
    assert umap_run["score"] > digits_reference["pcaTrustworthiness"]["10"] + 0.02, "UMAP should keep neighbours clearly better than PCA"
