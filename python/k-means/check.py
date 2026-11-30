"""K-means by hand, scikit-learn's k-means and the browser's k-means must agree, on the data of the graph."""
import json
from pathlib import Path

import numpy as np
from sklearn.cluster import KMeans

ROOT = Path(__file__).resolve().parents[2]


# numbers of the math section
def math_section_numbers(results: dict) -> None:
    # 1. the distance from (2, 3) to the centre (5, 7)
    x, first, second = np.array([2, 3]), np.array([5, 7]), np.array([1, 1])
    assert list(first - x) == [3, 4] and 3 ** 2 + 4 ** 2 == 9 + 16 == 25 and np.linalg.norm(x - first) == 5
    # 2. assign: the centre (1, 1) is closer, at the square root of 5
    assert list(x - second) == [1, 2] and 1 ** 2 + 2 ** 2 == 1 + 4 == 5
    assert round(np.sqrt(5), 2) == 2.24 == round(np.linalg.norm(x - second), 2)
    assert np.argmin([np.linalg.norm(x - first), np.linalg.norm(x - second)]) + 1 == 2
    # an exact tie goes to the centre with the smaller number: argmin in scratch.py and scikit-learn
    assert np.argmin([1.0, 1.0]) == 0
    tie = KMeans(n_clusters=2, init=np.array([[-1.0], [1.0]]), n_init=1).fit(np.array([[-3.0], [3.0]]))
    assert list(tie.cluster_centers_.ravel()) == [-3.0, 3.0] and tie.predict([[0.0]])[0] == 0
    # 2. move: the mean of 2, 4 and 9 has the smallest sum of squared distances
    three = np.array([2, 4, 9])
    assert (2 + 4 + 9) / 3 == 5 == three.mean()
    assert [(2 - 5) ** 2, (4 - 5) ** 2, (9 - 5) ** 2] == [9, 1, 16] and 9 + 1 + 16 == 26 == ((three - 5) ** 2).sum()
    assert [(2 - 4) ** 2, (4 - 4) ** 2, (9 - 4) ** 2] == [4, 0, 25] and 4 + 0 + 25 == 29 == ((three - 4) ** 2).sum()
    assert [(2 - 6) ** 2, (4 - 6) ** 2, (9 - 6) ** 2] == [16, 4, 9] and 16 + 4 + 9 == 29 == ((three - 6) ** 2).sum()
    grid = np.linspace(0, 12, 1201)
    assert grid[np.argmin([((three - m) ** 2).sum() for m in grid])] == 5, "no other place has a smaller sum"
    group = np.array([[1, 2], [3, 2], [2, 5]])
    assert (1 + 3 + 2) / 3 == 2 and (2 + 2 + 5) / 3 == 3 and list(group.mean(axis=0)) == [2, 3]
    # an empty group: the lesson's code leaves its centre; scikit-learn moves it onto the point farthest from the
    # centre of its own group (13 leaves the group of 10)
    line = np.array([[0.0], [1.0], [10.0], [13.0]])
    centres, groups, _ = results["scratch"]["k_means"](line, np.array([[0.0], [10.0], [100.0]]))
    assert centres[2, 0] == 100.0 and not np.any(groups == 2)
    empty = KMeans(n_clusters=3, init=np.array([[0.0], [10.0], [100.0]]), n_init=1, max_iter=1, algorithm="lloyd").fit(line)
    assert list(empty.cluster_centers_.ravel()) == [0.5, 10.0, 13.0]
    # 3. the inertia of that group: 2 + 2 + 4 = 8, and scikit-learn's inertia_ is the same sum
    squares = ((group - [2, 3]) ** 2).sum(axis=1)
    assert (1 - 2) ** 2 + (2 - 3) ** 2 == 2 and (3 - 2) ** 2 + (2 - 3) ** 2 == 2 and (2 - 2) ** 2 + (5 - 3) ** 2 == 4
    assert list(squares) == [2, 2, 4] and squares.sum() == 8
    assert KMeans(n_clusters=1, n_init=1).fit(group.astype(float)).inertia_ == 8.0
    # 4. the whole run by hand on 1, 2, 9 and 10
    points = np.array([1.0, 2.0, 9.0, 10.0])
    assert 0 + 0 + (9 - 2) ** 2 + (10 - 2) ** 2 == 0 + 0 + 49 + 64 == 113
    assert (2 + 9 + 10) / 3 == 7 and 0 + (2 - 7) ** 2 + (9 - 7) ** 2 + (10 - 7) ** 2 == 0 + 25 + 4 + 9 == 38
    assert abs(2 - 1) < abs(2 - 7) and 0 + 1 + 4 + 9 == 14
    assert (1 + 2) / 2 == 1.5 and (9 + 10) / 2 == 9.5 and 0.5 ** 2 == 0.25 and 4 * 0.25 == 1
    run = KMeans(n_clusters=2, init=np.array([[1.0], [2.0]]), n_init=1, algorithm="lloyd").fit(points.reshape(-1, 1))
    assert list(run.cluster_centers_.ravel()) == [1.5, 9.5] and run.inertia_ == 1.0
    ours = results["scratch"]["k_means"](points.reshape(-1, 1), np.array([[1.0], [2.0]]))
    assert list(ours[0].ravel()) == [1.5, 9.5] and ours[2] == 1.0
    # 6. scikit-learn draws a few candidates for each new centre (2 + int(ln k), 3 for k = 3) and keeps the best
    from sklearn.cluster import kmeans_plusplus
    assert 2 + int(np.log(3)) == 3
    blobs = results["scratch"]["points"]
    default = kmeans_plusplus(blobs, 3, random_state=4)[1]
    assert list(default) == list(kmeans_plusplus(blobs, 3, random_state=4, n_local_trials=3)[1])
    assert list(default) != list(kmeans_plusplus(blobs, 3, random_state=4, n_local_trials=1)[1]), "one candidate differs"
    # n_init="auto": one run with init="k-means++", 10 runs with init="random" (public check: the default gives the
    # inertia of the explicit count at the same seed, and not that of the other count)
    run = lambda **settings: KMeans(n_clusters=4, random_state=0, **settings).fit(blobs).inertia_
    assert run() == run(n_init=1) != run(n_init=10)
    assert run(init="random") == run(init="random", n_init=10) != run(init="random", n_init=1)
    # 3. neither move raises the inertia (and a move can leave it the same): 300 random starts of scratch.k_means
    rng = np.random.default_rng(3)
    for _ in range(300):
        centres = blobs[rng.choice(len(blobs), size=3, replace=False)]
        before = None
        for _ in range(20):
            distance = ((blobs[:, None] - centres[None]) ** 2).sum(axis=2)
            group = distance.argmin(axis=1)
            after_assign = distance.min(axis=1).sum()
            assert before is None or after_assign <= before + 1e-9, "assign never raises the inertia"
            centres = np.array([blobs[group == j].mean(axis=0) if np.any(group == j) else centres[j] for j in range(3)])
            before = sum(((blobs[group == j] - centres[j]) ** 2).sum() for j in range(3))
            assert before <= after_assign + 1e-9, "move never raises the inertia"
    assert KMeans().get_params()["init"] == "k-means++" and KMeans().get_params()["n_init"] == "auto"


def check(results: dict) -> None:
    math_section_numbers(results)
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
