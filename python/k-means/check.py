"""K-means by hand, scikit-learn's k-means and the browser's k-means must agree, on the data of the graph."""
import json
from pathlib import Path

import numpy as np
from sklearn.cluster import KMeans

ROOT = Path(__file__).resolve().parents[2]


def check(results: dict) -> None:
    scratch, library = results["scratch"], results["library"]

    # the snippets make the "blobs" data of the graph themselves
    saved = json.loads((ROOT / "src" / "data" / "datasets" / "clusters.json").read_text(encoding="utf-8"))["blobs"]["points"]
    for snippet in (scratch, library):
        assert np.allclose(snippet["points"], [[p["x"], p["y"]] for p in saved]), "the snippet's data is not the graph's data"
    points = scratch["points"]

    # from the same start, the by-hand version ends where scikit-learn ends
    for start in ([52, 87, 39], [87, 62, 47]):
        ours_centres, ours_group, ours_inertia = scratch["k_means"](points, points[start])
        theirs = KMeans(n_clusters=3, init=points[start], n_init=1, algorithm="lloyd", tol=0).fit(points)
        assert np.allclose(ours_centres, theirs.cluster_centers_, atol=1e-6), f"centres differ for the start {start}"
        assert np.array_equal(ours_group, theirs.labels_), f"groups differ for the start {start}"
        assert abs(ours_inertia - theirs.inertia_) < 1e-6

    # and the reference that the browser is tested against (the start from the points 0, 1, 2)
    reference = json.loads((ROOT / "tests" / "fixtures" / "unsupervised.json").read_text(encoding="utf-8"))["kmeans"][0]
    centres, group, inertia = scratch["k_means"](points, points[reference["start"]])
    assert np.allclose(centres, reference["centres"], atol=1e-6) and group.tolist() == reference["labels"]

    # what the lesson says
    assert abs(scratch["inertia"] - 78.37) < 0.01 and scratch["bad_inertia"] > 500, "lucky and unlucky start"
    assert abs(library["model"].inertia_ - scratch["inertia"]) < 1e-6, "scikit-learn's best run is the lucky run"
    assert abs(scratch["best_inertia"][3] - library["inertias"][3]) < 1e-6
    assert sum(value > 100 for value in library["random_start"]) >= 1, "at least one random start should get stuck"
    assert sum(value > 100 for value in library["careful_start"]) == 0, "the careful start should not get stuck here"
    assert library["share_right"](library["raw"].labels_) < 0.7 and library["share_right"](library["scaled"].labels_) > 0.95
