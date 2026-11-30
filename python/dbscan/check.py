"""DBSCAN by hand, scikit-learn's DBSCAN and the browser's DBSCAN must give the same clusters."""
import json
from pathlib import Path

import numpy as np
from sklearn.cluster import DBSCAN

ROOT = Path(__file__).resolve().parents[2]


# numbers of the math section
def math_section_numbers(results: dict) -> None:
    seven = np.array([1, 2, 3, 4, 4.9, 8, 20.0])
    within = lambda p: [float(q) for q in seven if abs(q - p) <= 1.2]
    # 1. the neighbourhood of the point 2 with the radius 1.2: 1, 2 and 3 (the distances 1, 0, 1; 4 is 2 away)
    assert [abs(q - 2) for q in (1, 2, 3, 4)] == [1, 0, 1, 2] and within(2) == [1, 2, 3] and len(within(2)) == 3
    # a point at exactly the radius counts (<=), in the lesson's code and in scikit-learn
    exact = DBSCAN(eps=1, min_samples=3).fit([[0.0], [1.0], [2.0]])
    assert exact.core_sample_indices_.tolist() == [1] and exact.labels_.tolist() == [0, 0, 0]
    _, is_core = results["scratch"]["dbscan"](np.array([[0.0, 0.0], [1.0, 0.0], [2.0, 0.0]]), 1, 3)
    assert is_core.tolist() == [False, True, False]
    # 2. 3 >= 3: the point 2 is a core point; the point 1 has 2 < 3
    assert 3 >= 3 and within(1) == [1, 2] and len(within(1)) == 2 < 3
    # 3. the table, and scikit-learn with min_samples=3 (it counts the point itself)
    counts = [len(within(p)) for p in seven]
    assert counts == [2, 3, 3, 3, 2, 1, 1]
    assert within(3) == [2, 3, 4] and within(4) == [3, 4, 4.9] and within(4.9) == [4, 4.9] and within(8) == [8]
    model = DBSCAN(eps=1.2, min_samples=3).fit(seven.reshape(-1, 1))
    assert model.core_sample_indices_.tolist() == [1, 2, 3], "the core points are 2, 3 and 4"
    assert model.labels_.tolist() == [0, 0, 0, 0, 0, -1, -1], "one cluster {1, 2, 3, 4, 4.9}; 8 and 20 are noise"
    assert round(4.9 - 1, 10) == 3.9
    # a border point within the radius of two clusters goes to the one that reaches it first (the order of the rows)
    rows = np.array([-0.4, -0.2, 0, 1, 2, 2.2, 2.4]).reshape(-1, 1)
    for order in (rows, rows[::-1]):
        found = DBSCAN(eps=1, min_samples=4).fit(order)
        label = dict(zip(order.ravel().tolist(), found.labels_.tolist()))
        assert sorted(order.ravel()[found.core_sample_indices_].tolist()) == [0, 2], "only 0 and 2 are core points"
        first_core = order.ravel()[found.core_sample_indices_[0]]
        assert label[1.0] == label[first_core], "the border point 1 joins the cluster found first"
    a = DBSCAN(eps=1, min_samples=4).fit(rows).labels_
    b = DBSCAN(eps=1, min_samples=4).fit(rows[::-1]).labels_[::-1]
    assert a[3] == a[2] and b[3] == b[4], "with one order 1 goes with 0, with the other order with 2"
    # the lesson's own code does the same
    ours = results["scratch"]["dbscan"]
    flat = np.c_[rows, np.zeros(len(rows))]
    c, _ = ours(flat, 1, 4)
    c_reverse, _ = ours(flat[::-1], 1, 4)
    c_reverse = c_reverse[::-1]
    assert c[3] == c[2] and c[3] != c[4], "the lesson's code, this order: 1 goes with 0"
    assert c_reverse[3] == c_reverse[4] and c_reverse[3] != c_reverse[2], "the lesson's code, reverse order: 1 goes with 2"
    # 4. the moons: the bend near 0.75; only radii of about 1.1 keep each moon in one piece
    points = results["scratch"]["points"]
    third = np.sort(np.sort(np.sqrt(((points[:, None] - points[None]) ** 2).sum(axis=2)), axis=1)[:, 3])
    assert round(third[89], 2) == 0.73 and third[99] - third[89] > third[89] - third[0], "the curve climbs in the last tenth"
    two_moons = lambda r: sorted(np.bincount(DBSCAN(eps=r, min_samples=4).fit_predict(points) + 1).tolist()) == [0, 50, 50]
    assert not two_moons(0.75) and not two_moons(1.0) and two_moons(1.05) and two_moons(1.1) and two_moons(1.3)
    assert not two_moons(1.35)


def check(results: dict) -> None:
    math_section_numbers(results)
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
