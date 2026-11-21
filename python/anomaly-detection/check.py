"""The by-hand scores must agree with the reference that the browser is tested against, on the data of the graph."""
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]


def check(results: dict) -> None:
    scratch, library = results["scratch"], results["library"]

    # the snippets make the "withOutliers" data of the graph themselves
    saved = json.loads((ROOT / "src" / "data" / "datasets" / "clusters.json").read_text(encoding="utf-8"))["withOutliers"]
    for snippet in (scratch, library):
        assert np.allclose(snippet["points"], [[p["x"], p["y"]] for p in saved["points"]]), "not the outlier data of the graph"
    assert [i for i, t in enumerate(saved["truth"]) if t == -1] == list(range(72, 80))

    # the distance in spreads is the reference of the browser
    reference = json.loads((ROOT / "tests" / "fixtures" / "unsupervised.json").read_text(encoding="utf-8"))["anomaly"][0]
    assert reference["dataset"] == "withOutliers"
    assert np.allclose(scratch["distance"], reference["distanceInSpreads"], atol=1e-9), "distances differ from the reference"

    # what the lesson says
    assert sorted(scratch["strangest"].tolist())[-7:] == [72, 73, 74, 75, 76, 77, 79], "seven planted points should be among the strangest"
    assert 78 not in scratch["strangest"] and scratch["distance"][78] < 0.1, "the point between the groups is not found by the bell"
    assert scratch["minutes"][np.abs(scratch["z"]) > 2].tolist() == [58.0]
    assert scratch["mean_cuts"][20.0] < scratch["mean_cuts"][5.0] < scratch["mean_cuts"][3.0], "the far value should need the fewest cuts"
    assert 78 not in library["flagged"]["one bell (EllipticEnvelope)"]
    assert 78 in library["flagged"]["local outlier factor"], "the local method should find the point between the groups"
