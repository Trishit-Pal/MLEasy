"""PCA by hand, scikit-learn's PCA and the browser's PCA must agree, on the data of the graphs."""
import json
from pathlib import Path

import numpy as np
from sklearn.decomposition import PCA

ROOT = Path(__file__).resolve().parents[2]


# numbers of the math section
def math_section_numbers(results: dict) -> None:
    small = results["scratch"]["small"]
    # 1. centring: both means are 3
    assert (5 + 4 + 1 + 2) / 4 == 3 == (4 + 5 + 2 + 1) / 4 and small.mean(axis=0).tolist() == [3, 3]
    centred = small - 3
    assert centred.tolist() == [[2, 1], [1, 2], [-2, -1], [-1, -2]]
    # 1. the covariance matrix, divided by n - 1 as scikit-learn's PCA and np.cov do
    assert [2 ** 2, 1 ** 2, (-2) ** 2, (-1) ** 2] == [4, 1, 4, 1] and round((4 + 1 + 4 + 1) / 3, 2) == 3.33
    assert 2 * 1 + 1 * 2 + (-2) * (-1) + (-1) * (-2) == 8 and round(8 / 3, 2) == 2.67
    C = np.cov(small, rowvar=False)
    assert C.round(2).tolist() == [[3.33, 2.67], [2.67, 3.33]] and np.allclose(C, centred.T @ centred / 3)
    model = PCA().fit(small)
    assert np.allclose(model.get_covariance(), C), "scikit-learn's PCA divides by n - 1 too"
    # 2. (1, 0) is turned; the opposite of a special direction is special too
    assert (C @ [1, 0]).round(2).tolist() == [3.33, 2.67] == [round(C[0, 0] * 1 + C[0, 1] * 0, 2), round(C[1, 0] * 1 + C[1, 1] * 0, 2)]
    v = np.array([1, 1]) / np.sqrt(2)
    assert np.allclose(C @ -v, 6 * -v)
    # 3. the direction (1, 1) is stretched 6 times, (1, -1) by 0.67; divided by the length sqrt(2)
    assert round(3.33 + 2.67, 10) == 6 and np.allclose(C @ [1, 1], [6, 6])
    assert np.allclose(C @ [1, -1], (2 / 3) * np.array([1, -1])) and round(2 / 3, 2) == 0.67
    assert round(1 / np.sqrt(2), 3) == 0.707
    for ours, theirs in zip([v, np.array([1, -1]) / np.sqrt(2)], model.components_):
        assert np.allclose(ours, theirs) or np.allclose(ours, -theirs), "scikit-learn may give the other sign"
    _, by_hand, _ = results["scratch"]["pca"](small)
    assert by_hand[1].round(3).tolist() == [-0.707, 0.707], "the code below gives the second direction the other sign"
    # 3. the projection: a dot product of the centred point (2, 1)
    assert round(2 * 0.707 + 1 * 0.707, 2) == 2.12 == round(np.array([2, 1]) @ v, 2)
    assert round(2 * 0.707 - 1 * 0.707, 2) == 0.71 == round(np.array([2, 1]) @ np.array([1, -1]) / np.sqrt(2), 2)
    assert round((centred @ by_hand.T)[0, 1], 2) == -0.71
    assert abs(v @ v - 1) < 1e-12, "the directions have the length 1"
    assert abs(v @ (np.array([1, -1]) / np.sqrt(2))) < 1e-12, "the two directions meet at a right angle"
    # 4. the share: 6 / (6 + 0.67); the total is the diagonal of C; with n instead of n - 1 the share stays
    assert round(6 / (6 + 0.67), 2) == 0.90 == round(model.explained_variance_ratio_[0], 2)
    assert model.explained_variance_.round(2).tolist() == [6, 0.67]
    assert np.isclose(C[0, 0], 10 / 3) and round(10 / 3 + 10 / 3, 2) == 6.67 == round(np.trace(C), 2) == round(6 + 0.67, 2)
    by_n = np.linalg.eigvalsh(centred.T @ centred / 4)[::-1]
    assert by_n.round(2).tolist() == [4.5, 0.5] and 4.5 / (4.5 + 0.5) == 0.9
    # 5. going back: the first point from its two numbers, and from the first number only
    assert round(2.12 * 0.707, 2) == 1.50 and round(0.71 * 0.707, 2) == 0.50
    assert 3 + 1.5 + 0.5 == 5 and 3 + 1.5 - 0.5 == 4
    z = centred[0] @ np.array([v, np.array([1, -1]) / np.sqrt(2)]).T
    assert np.allclose(3 + z[0] * v + z[1] * np.array([1, -1]) / np.sqrt(2), [5, 4])
    assert np.allclose(3 + z[0] * v, [4.5, 4.5]) and 0.5 ** 2 + 0.5 ** 2 == 0.5
    # step 5 (old sentence): the mean squared distance divides by n, the dropped spread by n - 1
    dropped = (centred @ (np.array([1, -1]) / np.sqrt(2))) ** 2
    assert np.isclose(dropped.mean(), 0.5) and np.isclose(dropped.mean(), model.explained_variance_[1] * 3 / 4)


def check(results: dict) -> None:
    math_section_numbers(results)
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
