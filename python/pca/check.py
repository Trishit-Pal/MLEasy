"""PCA by hand, scikit-learn's PCA and the browser's PCA must agree, on the data of the graphs."""
import json
from pathlib import Path

import numpy as np
from sklearn.decomposition import PCA

ROOT = Path(__file__).resolve().parents[2]


def check(results: dict) -> None:
    scratch, library = results["scratch"], results["library"]
    datasets = ROOT / "src" / "data" / "datasets"

    # the snippets make the data of the graphs themselves
    stretched = json.loads((datasets / "clusters.json").read_text(encoding="utf-8"))["stretched"]["points"]
    assert np.allclose(scratch["points"], [[p["x"], p["y"]] for p in stretched]), "not the stretched data of the graph"
    cloud = json.loads((datasets / "cloud3d.json").read_text(encoding="utf-8"))
    assert np.allclose(library["cloud"], [[p["x"], p["y"], p["z"]] for p in cloud]), "not the 3-D data of the graph"

    # the by-hand version agrees with scikit-learn (a direction and its opposite are the same)
    theirs = PCA().fit(scratch["points"])
    assert np.allclose(scratch["spread"], theirs.explained_variance_, atol=1e-9), "spreads differ from scikit-learn"
    for ours, reference in zip(scratch["directions"], theirs.components_):
        assert abs(abs(ours @ reference) - 1) < 1e-9, "a direction differs from scikit-learn"

    # and with the reference that the browser is tested against
    reference = json.loads((ROOT / "tests" / "fixtures" / "unsupervised.json").read_text(encoding="utf-8"))["pca"]
    by_name = {case["dataset"]: case for case in reference}
    assert np.allclose(scratch["spread"], by_name["stretched"]["variances"], atol=1e-9)
    assert np.allclose(library["model"].explained_variance_ratio_, by_name["cloud3d"]["ratios"][:2], atol=1e-9)

    # the small example of the lesson: spread 6 and 0.67 along the two diagonals
    small_mean, small_directions, small_spread = scratch["pca"](scratch["small"])
    assert np.allclose(small_mean, [3, 3]) and np.allclose(small_spread, [6, 2 / 3])
    assert abs(abs(small_directions[0] @ np.array([1, 1]) / np.sqrt(2)) - 1) < 1e-9

    # what the lesson says
    assert abs(scratch["error"] - scratch["spread"][1] * 89 / 90) < 1e-9, "the error is the spread that was dropped"
    assert library["raw"].explained_variance_ratio_[0] > 0.999 and abs(library["raw"].components_[0][1]) > 0.999, "raw: income decides"
    assert abs(abs(library["scaled"].components_[0][0]) - abs(library["scaled"].components_[0][1])) < 1e-9, "scaled: both inputs count the same"
