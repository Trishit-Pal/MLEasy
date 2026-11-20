"""The by-hand clustering, SciPy and the browser must make the same joins."""
import json
from pathlib import Path

import numpy as np
from scipy.cluster.hierarchy import linkage

ROOT = Path(__file__).resolve().parents[2]


def check(results: dict) -> None:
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
