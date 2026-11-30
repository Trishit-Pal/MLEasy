"""The by-hand clustering, SciPy and the browser must make the same joins."""
import json
from pathlib import Path

import numpy as np
from scipy.cluster.hierarchy import linkage
from sklearn.cluster import AgglomerativeClustering

ROOT = Path(__file__).resolve().parents[2]


# numbers of the math section
def math_section_numbers(results: dict) -> None:
    # 1 to 3: the two groups A = {1, 2} and B = {8, 9.2}; the four pairs
    A, B = np.array([1.0, 2.0]), np.array([8.0, 9.2])
    pairs = np.abs(A[:, None] - B[None, :]).ravel()
    assert [8 - 1, round(9.2 - 1, 10), 8 - 2, round(9.2 - 2, 10)] == [7, 8.2, 6, 7.2] == [round(v, 10) for v in pairs]
    assert pairs.min() == 6 and round(pairs.max(), 10) == 8.2                       # single, complete
    assert len(A) * len(B) == 2 * 2 == 4 and round(7 + 8.2 + 6 + 7.2, 10) == 28.4 and round(28.4 / 4, 10) == 7.1
    assert round(pairs.mean(), 10) == 7.1                                            # average
    # 4. the distance table of the five points and the three joins by hand
    five = np.array([1.0, 2.0, 4.5, 8.0, 9.2])
    table = np.round(np.abs(five[:, None] - five[None, :]), 10)
    assert table.tolist() == [[0, 1, 3.5, 7, 8.2], [1, 0, 2.5, 6, 7.2], [3.5, 2.5, 0, 3.5, 4.7],
                              [7, 6, 3.5, 0, 1.2], [8.2, 7.2, 4.7, 1.2, 0]]
    assert min(3.5, 2.5) == 2.5 and min(3.5, 4.7) == 3.5 and max(3.5, 2.5) == 3.5 and max(3.5, 4.7) == 4.7
    assert (3.5 + 2.5) / 2 == 3 and round((3.5 + 4.7) / 2, 10) == 4.1
    last = [7, 8.2, 6, 7.2, 3.5, 4.7]
    assert round(sum(last), 10) == 36.6 and round(36.6 / 6, 10) == 6.1
    heights = {m: np.round(linkage(five.reshape(-1, 1), method=m)[:, 2], 2).tolist()
               for m in ("single", "complete", "average", "ward")}
    assert heights == {"single": [1, 1.2, 2.5, 3.5], "complete": [1, 1.2, 3.5, 8.2],
                       "average": [1, 1.2, 3, 6.1], "ward": [1, 1.2, 3.46, 9.45]}
    # 6. Ward: the growth of the inertia when A and B are joined, and the height that SciPy and scikit-learn report
    assert A.mean() == 1.5 and round(B.mean(), 10) == 8.6 and 2 * 2 / (2 + 2) == 1
    assert round(8.6 - 1.5, 10) == 7.1 and round(7.1 ** 2, 10) == 50.41
    inertia = lambda v: ((v - v.mean()) ** 2).sum()
    joined = np.r_[A, B]
    assert round(joined.mean(), 10) == 5.05 and round(inertia(A), 10) == 0.5 and round(inertia(B), 10) == 0.72
    assert round(inertia(joined), 10) == 51.63 and round(51.63 - 0.5 - 0.72, 10) == 50.41
    assert round(inertia(joined) - inertia(A) - inertia(B), 10) == round(1 * (B.mean() - A.mean()) ** 2, 10)
    assert round(2 * 50.41, 10) == 100.82 and round(np.sqrt(100.82), 2) == 10.04
    factor = 2 * len(A) * len(B) / (len(A) + len(B))
    assert 2 * 2 * 2 / 4 == 2 == factor and round((np.sqrt(2) * 7.1) ** 2, 10) == 100.82
    assert round(np.sqrt(factor) * abs(B.mean() - A.mean()), 2) == 10.04 == round(linkage(np.r_[A, B].reshape(-1, 1), method="ward")[-1, 2], 2)
    # scikit-learn keeps the heights in distances_ only with compute_distances=True (or a distance_threshold)
    plain = AgglomerativeClustering(n_clusters=1, linkage="ward").fit(np.r_[A, B].reshape(-1, 1))
    assert not hasattr(plain, "distances_")
    assert round(linkage(joined.reshape(-1, 1), method="ward")[-1, 2], 2) == 10.04
    assert round(np.sqrt(2 * 2 * 1 / 3) * (4.5 - 1.5), 2) == round(np.sqrt(4 / 3) * 3, 2) == 3.46
    ward = AgglomerativeClustering(n_clusters=1, linkage="ward", compute_distances=True).fit(five.reshape(-1, 1))
    assert np.round(ward.distances_, 2).tolist() == heights["ward"], "scikit-learn reports the same Ward heights"


def check(results: dict) -> None:
    math_section_numbers(results)
    scratch, library = results["scratch"], results["library"]

    # the by-hand version makes the same joins as SciPy, at the same distances
    for method, joins in scratch["all_joins"].items():
        theirs = linkage(scratch["points"], method=method)
        assert np.allclose([distance for _, _, distance in joins], theirs[:, 2], atol=1e-9), f"{method}: distances differ from SciPy"
        assert [len(a) + len(b) for a, b, _ in joins] == [int(size) for size in theirs[:, 3]], f"{method}: sizes differ from SciPy"

    # and the reference that the browser is tested against
    reference = json.loads((ROOT / "tests" / "fixtures" / "unsupervised.json").read_text(encoding="utf-8"))
    for method, joins in scratch["all_joins"].items():
        assert np.allclose([distance for _, _, distance in joins], [row[2] for row in reference["hierarchicalByHand"][method]], atol=1e-9)
    assert scratch["cut"](scratch["all_joins"]["single"], 5, 2) == [[0, 1, 2], [3, 4]]

    # the library example uses the data of the graph
    saved = json.loads((ROOT / "src" / "data" / "datasets" / "clusters.json").read_text(encoding="utf-8"))
    for name in ("blobs", "moons"):
        assert np.allclose(library[name], [[p["x"], p["y"]] for p in saved[name]["points"]]), f"not the {name} data of the graph"
    blobs_reference = next(case for case in reference["hierarchical"] if case["dataset"] == "blobs" and case["linkage"] == "average")
    assert np.allclose(library["tree"][:, 2], blobs_reference["distances"], atol=1e-9)

    # what the lesson says: only single linkage finds the two moons
    assert library["found"]["single"] == 1.0
    assert all(library["found"][method] < 1.0 for method in ("complete", "average", "ward")), "the other linkages should cut a moon"
