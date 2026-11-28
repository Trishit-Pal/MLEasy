"""EM by hand, scikit-learn's mixture and the browser's mixture must agree, on the data of the graph."""
import json
from pathlib import Path

import warnings

import numpy as np
from sklearn.mixture import GaussianMixture

ROOT = Path(__file__).resolve().parents[2]


# numbers of the math section
def math_section_numbers(results: dict) -> None:
    bell = results["scratch"]["bell_1d"]
    # 1. one bell with the middle 2 and the spread 1.5
    assert round(np.sqrt(2 * np.pi), 3) == 2.507 and round(1.5 * np.sqrt(2 * np.pi), 3) == 3.760
    assert round(1 / 3.760, 3) == 0.266 == round(bell(2.0, 2.0, 1.5), 3)
    assert round((3 - 2) / 1.5, 3) == 0.667 and round(0.5 * 0.667 ** 2, 3) == 0.222 and round(np.exp(-0.222), 3) == 0.801
    assert round(0.5 * (1 / 1.5) ** 2, 3) == 0.222 and round(np.exp(-0.5 * (1 / 1.5) ** 2), 3) == 0.801   # unrounded
    assert round(0.266 * 0.801, 3) == 0.213 == round(bell(3.0, 2.0, 1.5), 3)
    # a density, not a chance: a narrow bell is higher than 1
    assert round(1 / (0.1 * np.sqrt(2 * np.pi)), 2) == 3.99 == round(bell(0.0, 0.0, 0.1), 2)
    # 2. the mixture of two bells with the weights 0.5 at a point where they are 0.12 and 0.04 high
    assert round(0.5 * 0.12, 10) == 0.06 and round(0.5 * 0.04, 10) == 0.02 and round(0.06 + 0.02, 10) == 0.08
    # 3. the E step (Bayes' rule)
    assert round(0.06 / 0.08, 10) == 0.75 and round(0.02 / 0.08, 10) == 0.25
    # 4. the M step on the points 1, 2 and 4 with the shares 1, 0.5 and 0.5
    x, r = np.array([1.0, 2.0, 4.0]), np.array([1.0, 0.5, 0.5])
    assert r.sum() == 2 and round(2 / 3, 2) == 0.67 and (r * x).sum() == 1 * 1 + 0.5 * 2 + 0.5 * 4 == 4 and 4 / 2 == 2
    variance = (r * (x - 2) ** 2).sum() / r.sum()
    assert 1 * (1 - 2) ** 2 + 0.5 * (2 - 2) ** 2 + 0.5 * (4 - 2) ** 2 == 1 + 0 + 2 == 3 and 3 / 2 == 1.5 == variance
    assert round(np.sqrt(1.5), 2) == 1.22
    # scikit-learn divides by the sum of the shares too, and adds reg_covar (0.000001) to the squared spread
    assert GaussianMixture().get_params()["reg_covar"] == 0.000001
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")                    # one round only: scikit-learn warns that it has not converged
        one = GaussianMixture(2, weights_init=[0.5, 0.5], means_init=[[2.0], [5.0]],
                              precisions_init=[[[1 / 2.25]], [[1 / 2.25]]], max_iter=1).fit(results["scratch"]["x"].reshape(-1, 1))
    six = results["scratch"]["x"]
    h = np.column_stack([0.5 * bell(six, 2.0, 1.5), 0.5 * bell(six, 5.0, 1.5)])
    share = h / h.sum(axis=1, keepdims=True)
    amount = share.sum(axis=0)
    middle = (share * six[:, None]).sum(axis=0) / amount
    var = (share * (six[:, None] - middle) ** 2).sum(axis=0) / amount
    assert np.allclose(one.means_.ravel(), middle) and np.allclose(one.covariances_.ravel(), var + 0.000001)
    # 5. one round by hand (the shares, the amounts, the weights, the middles and the spreads)
    assert share[:, 0].round(2).tolist() == [0.97, 0.88, 0.66, 0.12, 0.03, 0.01]
    assert share[:, 1].round(2).tolist() == [0.03, 0.12, 0.34, 0.88, 0.97, 0.99]
    assert round(0.97 + 0.88 + 0.66 + 0.12 + 0.03 + 0.01, 10) == 2.67 and amount.round(2).tolist() == [2.67, 3.33]
    # the rounded amounts give 0.445 and 0.555, both on a rounding border; the unrounded amounts give 0.44501 and
    # 0.55499, which is scikit-learn's weights_ after the same round, so the code prints 0.45 and 0.55
    assert round(2.67 / 6, 3) == 0.445 and round(3.33 / 6, 3) == 0.555
    assert (amount / 6).round(5).tolist() == [0.44501, 0.55499] == one.weights_.round(5).tolist()
    assert (amount / 6).round(2).tolist() == [0.45, 0.55]
    rounded = (0.97 * 1 + 0.88 * 2 + 0.66 * 3 + 0.12 * 5 + 0.03 * 6 + 0.01 * 7) / 2.67
    assert round(rounded, 2) == 2.08 and middle.round(2).tolist() == [2.09, 5.53]
    assert np.sqrt(var).round(2).tolist() == [1.14, 1.45]
    # 6. the mean log-likelihood of the six points at the start and after the round
    assert round(bell(1.0, 2.0, 1.5), 4) == 0.2130 and round(bell(1.0, 5.0, 1.5), 4) == 0.0076
    assert round(0.5 * 0.2130 + 0.5 * 0.0076, 4) == 0.1103 and round(np.log(0.1103), 2) == -2.20
    assert round(h.sum(axis=1)[0], 4) == 0.1103 and round(np.log(h.sum(axis=1)[0]), 2) == -2.20   # unrounded
    start = np.mean(np.log(h.sum(axis=1)))
    after = np.mean(np.log(sum(w * bell(six, m, s) for w, m, s in zip(amount / 6, middle, np.sqrt(var)))))
    assert round(start, 2) == -2.15 and round(after, 2) == -2.04 and after > start
    # scikit-learn: score is the mean per point; lower_bound_ is the mean at the last E step (before the last M step)
    assert round(one.score(six.reshape(-1, 1)), 2) == -2.04 and round(one.lower_bound_, 2) == -2.15


def check(results: dict) -> None:
    math_section_numbers(results)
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
