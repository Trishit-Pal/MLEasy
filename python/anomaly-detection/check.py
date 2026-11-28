"""The by-hand scores must agree with the reference that the browser is tested against, on the data of the graph."""
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]


# numbers of the math section
def math_section_numbers(results: dict) -> None:
    from sklearn.ensemble import IsolationForest
    from sklearn.ensemble._iforest import _average_path_length
    from sklearn.preprocessing import StandardScaler
    scratch, library = results["scratch"], results["library"]
    minutes = scratch["minutes"]
    # 1. the z-score of the slow day; the spread divided by n - 1 (ddof=1), and by n as in StandardScaler
    assert round(minutes.mean(), 1) == 33.1 and round(minutes.std(ddof=1), 2) == 8.88
    assert round((58 - minutes.mean()) / minutes.std(ddof=1), 1) == 2.8 and round(58 - 33.1, 1) == 24.9
    assert np.abs(scratch["z"][:9]).max() < 0.6
    assert round(minutes.std(), 2) == 8.42 and round(StandardScaler().fit_transform(minutes.reshape(-1, 1))[-1, 0], 2) == 2.96
    # 2. the distance in spreads: spreads 2 and 1, the point 4 to the right and 1 up
    cov = np.diag([2.0 ** 2, 1.0 ** 2])
    x = np.array([4.0, 1.0])
    assert 4 / 2 == 2 and 1 / 1 == 1 and round(np.sqrt(2 ** 2 + 1 ** 2), 2) == 2.24 == round(np.sqrt(x @ np.linalg.inv(cov) @ x), 2)
    # 3. the first cut isolates 20 with the chance 15 / 19; the mean cuts of the code
    assert round(15 / 19, 2) == 0.79 and 20 - 5 == 15 and 20 - 1 == 19
    assert round(scratch["mean_cuts"][20.0], 2) == 1.25 and round(scratch["mean_cuts"][3.0], 2) == 3.89
    # 4. the score: 3.3 cuts, 1 cut and 15 cuts with the usual number 7.5
    assert round(3.3 / 7.5, 2) == 0.44 and round(2 ** -0.44, 2) == 0.74 and round(2 ** -(3.3 / 7.5), 2) == 0.74
    assert round(1 / 7.5, 2) == 0.13 and round(2 ** -(1 / 7.5), 2) == 0.91 and 15 / 7.5 == 2 and 2 ** -2 == 0.25
    assert 2 ** -1 == 0.5 and 2 ** 0 == 1
    # c(n) as the paper and scikit-learn define it: 2 (ln(n - 1) + 0.5772) - 2 (n - 1) / n
    assert round(np.log(63), 4) == 4.1431 and round(np.log(63) + 0.5772, 4) == 4.7203
    assert round(2 * 4.7203, 4) == 9.4406 and 2 * 63 / 64 == 1.96875
    c64 = 2 * (np.log(63) + np.euler_gamma) - 2 * 63 / 64
    assert round(c64, 2) == 7.47 == round(_average_path_length([64])[0], 2) and round(9.4406 - 1.96875, 2) == 7.47
    assert round(c64, 1) == 7.5
    # the scores of the text are the same with the unrounded c(64) = 7.47
    assert [round(2 ** -(h / c64), 2) for h in (3.3, 1, 15)] == [0.74, 0.91, 0.25]
    exact_harmonic = 2 * sum(1 / i for i in range(1, 64)) - 2 * 63 / 64
    assert round(exact_harmonic, 2) == 7.49, "the exact harmonic number gives almost the same"
    # scikit-learn: score_samples is minus the score; decision_function subtracts offset_
    forest = library["detectors"]["isolation forest"]
    assert forest.max_samples_ == min(256, len(scratch["points"])) == 80, "n of c(n) is the sample of each tree"
    places = np.array([[3.0, 4.0], [5.0, 5.0], [9.5, 0.5]])
    assert forest.score_samples(places).round(3).tolist() == [-0.404, -0.499, -0.745]
    assert np.allclose(forest.decision_function(places), forest.score_samples(places) - forest.offset_)
    auto = IsolationForest(random_state=0).fit(scratch["points"])
    assert auto.offset_ == -0.5 and IsolationForest().get_params()["contamination"] == "auto"
    assert np.sum(forest.decision_function(scratch["points"]) < 0) == 8 and np.mean(forest.decision_function(scratch["points"]) < 0) == 0.1, "contamination=0.1 flags a tenth: 8 of the 80 rows"


def check(results: dict) -> None:
    math_section_numbers(results)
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
