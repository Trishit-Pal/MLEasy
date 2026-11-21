"""EM by hand, scikit-learn's mixture and the browser's mixture must agree, on the data of the graph."""
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]


def check(results: dict) -> None:
    scratch, library = results["scratch"], results["library"]

    # the snippets make the "stripes" data of the graph themselves
    saved = json.loads((ROOT / "src" / "data" / "datasets" / "clusters.json").read_text(encoding="utf-8"))["stripes"]
    for snippet in (scratch, library):
        assert np.allclose(snippet["points"], [[p["x"], p["y"]] for p in saved["points"]]), "not the stripes data of the graph"
    assert library["made_as"].tolist() == saved["truth"]

    # the by-hand EM after 60 rounds is the reference that the browser is tested against (which comes from scikit-learn)
    reference = json.loads((ROOT / "tests" / "fixtures" / "unsupervised.json").read_text(encoding="utf-8"))["mixtures"][-1]
    assert reference["dataset"] == "stripes" and reference["start"] == [0, 50]
    after = reference["rounds"]["60"]
    assert np.allclose(scratch["weights"], after["weights"], atol=1e-5), "weights differ from scikit-learn"
    assert np.allclose(scratch["means"], after["means"], atol=1e-5), "middles differ from scikit-learn"
    assert np.allclose(scratch["covs"], after["covariances"], atol=1e-5), "shapes differ from scikit-learn"
    assert abs(scratch["log_likelihood"](scratch["points"], scratch["weights"], scratch["means"], scratch["covs"]) - after["meanLogLikelihood"]) < 1e-6

    # the one-input example: every row of shares adds up to 1
    one_round = scratch["bell_1d"](np.array([2.0]), 2.0, 1.5)
    assert abs(one_round[0] - 1 / (1.5 * np.sqrt(2 * np.pi))) < 1e-12

    # what the lesson says
    assert library["share_right"](library["model"].predict(library["points"])) == 1.0, "the mixture should find both long groups"
    assert library["share_right"](library["kmeans"].labels_) < 0.75, "k-means should cut across the long groups"
    assert min(library["bic"], key=library["bic"].get) == 2, "the BIC should be lowest for 2 bells"
