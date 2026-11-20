"""DBSCAN by hand, scikit-learn's DBSCAN and the browser's DBSCAN must give the same clusters."""
import json
from pathlib import Path

import numpy as np
from sklearn.cluster import DBSCAN

ROOT = Path(__file__).resolve().parents[2]


def check(results: dict) -> None:
    scratch, library = results["scratch"], results["library"]

    # the snippets make the data of the graph themselves
    saved = json.loads((ROOT / "src" / "data" / "datasets" / "clusters.json").read_text(encoding="utf-8"))
    moons = [[p["x"], p["y"]] for p in saved["moons"]["points"]]
    assert np.allclose(scratch["points"], moons) and np.allclose(library["moons"], moons), "not the moons data of the graph"
    assert np.allclose(library["table"], [[p["x"], p["y"]] for p in saved["withOutliers"]["points"]]), "not the outlier data of the graph"

    # the by-hand version gives the same clusters and the same core points as scikit-learn
    for radius, (cluster, is_core) in scratch["results"].items():
        theirs = DBSCAN(eps=radius, min_samples=4).fit(scratch["points"])
        assert np.array_equal(cluster, theirs.labels_), f"clusters differ for the radius {radius}"
        assert np.array_equal(np.where(is_core)[0], theirs.core_sample_indices_), f"core points differ for the radius {radius}"

    # and the reference that the browser is tested against (moons, radius 0.6)
    reference = next(c for c in json.loads((ROOT / "tests" / "fixtures" / "unsupervised.json").read_text(encoding="utf-8"))["dbscan"] if c["dataset"] == "moons" and c["eps"] == 0.6)
    cluster, _ = scratch["dbscan"](scratch["points"], 0.6, 4)
    assert cluster.tolist() == reference["labels"]

    # what the lesson says
    assert library["share_right"](library["labels"]) == 1.0 and library["share_right"](library["kmeans_labels"]) < 0.95
    assert np.where(library["found"] == -1)[0].tolist() == list(range(72, 80)), "the noise points should be the eight strange rows"
