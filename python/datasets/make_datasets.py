"""Writes the small datasets that both the Python snippets and the browser graphs use.

Run from the project root:  .venv/Scripts/python python/datasets/make_datasets.py

The three data lines below are repeated at the top of the Python snippets on the site,
so a learner who copies a snippet gets exactly the same numbers as the graph.
"""
import json
from pathlib import Path

import numpy as np

OUT_DIR = Path(__file__).resolve().parents[2] / "src" / "data" / "datasets"


def hours_score():
    rng = np.random.default_rng(0)
    hours = rng.uniform(0.5, 5, size=30)
    score = 10 + 8 * hours + rng.normal(0, 4, size=30)
    return [{"x": float(x), "y": float(y)} for x, y in zip(hours, score)]


def wavy():
    """A curved pattern: good for showing a model that is too simple or too flexible."""
    rng = np.random.default_rng(1)
    x = rng.uniform(0, 5, size=40)
    y = 20 + 15 * np.sin(1.3 * x) + rng.normal(0, 4, size=40)
    return [{"x": float(a), "y": float(b)} for a, b in zip(x, y)]


def scores():
    """Scores from a pretend classifier: 20 examples of class 0 and 20 of class 1."""
    rng = np.random.default_rng(2)
    class0 = np.clip(rng.normal(0.35, 0.15, size=20), 0, 1)
    class1 = np.clip(rng.normal(0.65, 0.15, size=20), 0, 1)
    rows = [{"score": float(s), "label": 0} for s in class0] + [{"score": float(s), "label": 1} for s in class1]
    return rows


def age_salary():
    """Two inputs with very different sizes (age in years, salary in rupees) and one answer to predict."""
    rng = np.random.default_rng(3)
    age = rng.uniform(20, 60, size=40)
    salary = np.clip(20000 + 1500 * (age - 20) + rng.normal(0, 12000, size=40), 15000, None)
    spend = 50 * age + 0.02 * salary + rng.normal(0, 300, size=40)   # money spent on travel in a month
    return [{"age": float(a), "salary": float(s), "spend": float(t)} for a, s, t in zip(age, salary, spend)]


def braking():
    """How far a car travels before it stops (metres) at different speeds (km/h). The pattern is a curve."""
    rng = np.random.default_rng(6)
    speed = np.round(rng.uniform(10, 110, size=24), 1)
    distance = np.round(np.maximum(0.28 * speed + speed ** 2 / 180 + rng.normal(0, 4, size=24), 1.0), 1)
    return [{"x": float(s), "y": float(d)} for s, d in zip(speed, distance)]


def pass_fail():
    """Hours studied by 24 students, and whether each one passed the exam (1) or failed (0)."""
    rng = np.random.default_rng(7)
    hours = np.round(rng.uniform(0.5, 9.5, size=24), 1)
    chance = 1 / (1 + np.exp(-1.2 * (hours - 5)))          # the more hours, the higher the chance to pass
    passed = (rng.uniform(size=24) < chance).astype(int)
    return [{"x": float(h), "label": int(p)} for h, p in zip(hours, passed)]


def _rescale(X, low=1.0, high=9.0):
    """Moves and stretches both inputs so that they run from low to high: every graph can use the axes 0 to 10."""
    span = X.max(axis=0) - X.min(axis=0)
    return low + (high - low) * (X - X.min(axis=0)) / span


def _rows(X, y):
    return [{"x": round(float(a), 3), "y": round(float(b), 3), "label": int(c)} for (a, b), c in zip(_rescale(X), y)]


def classes():
    """Small two-input datasets with a class for every point, for the classification lessons."""
    from sklearn.datasets import make_blobs, make_circles, make_moons

    blobs_X, blobs_y = make_blobs(n_samples=60, centers=[[-3, -2], [3, 2]], cluster_std=1.0, random_state=0)
    overlap_X, overlap_y = make_blobs(n_samples=60, centers=[[-1.2, -1], [1.2, 1]], cluster_std=1.3, random_state=1)
    moons_X, moons_y = make_moons(n_samples=60, noise=0.15, random_state=2)
    circles_X, circles_y = make_circles(n_samples=60, noise=0.08, factor=0.45, random_state=3)
    rng = np.random.default_rng(4)
    xor_X = rng.uniform(-1, 1, size=(60, 2))
    xor_X += 0.15 * np.sign(xor_X)                       # a small gap between the four corners
    xor_y = ((xor_X[:, 0] > 0) != (xor_X[:, 1] > 0)).astype(int)
    three_X, three_y = make_blobs(n_samples=75, centers=[[-3, -2], [3, -2], [0, 3]], cluster_std=1.4, random_state=5)   # wide enough to overlap a little
    return {
        "blobs": {"label": "Two separate groups", "points": _rows(blobs_X, blobs_y)},
        "overlap": {"label": "Two groups that overlap", "points": _rows(overlap_X, overlap_y)},
        "moons": {"label": "Two half moons", "points": _rows(moons_X, moons_y)},
        "circles": {"label": "A ring around a centre", "points": _rows(circles_X, circles_y)},
        "xor": {"label": "Four corners (XOR)", "points": _rows(xor_X, xor_y)},
        "three": {"label": "Three groups", "points": _rows(three_X, three_y)},
    }


def clusters():
    """Two-input datasets WITHOUT labels, for the unsupervised lessons.

    "truth" says which group each point was made from (-1 = a planted outlier). It is never shown to a model;
    tests and pictures use it to judge the result.
    """
    from sklearn.datasets import make_blobs, make_circles, make_moons

    def rows(X, truth):
        return {
            "points": [{"x": round(float(a), 3), "y": round(float(b), 3)} for a, b in _rescale(X)],
            "truth": [int(t) for t in truth],
        }

    blobs_X, blobs_t = make_blobs(n_samples=90, centers=[[-4, -2], [4, -2], [0, 4]], cluster_std=1.0, random_state=11)

    rng = np.random.default_rng(12)                       # one small tight group, one middle group, one wide loose group
    uneven_X = np.vstack([
        rng.normal([-3.5, 2.5], 0.35, size=(40, 2)),
        rng.normal([-2.5, -3.0], 0.8, size=(30, 2)),
        rng.normal([3.0, 0.0], 1.9, size=(40, 2)),
    ])
    uneven_t = np.repeat([0, 1, 2], [40, 30, 40])

    moons_X, moons_t = make_moons(n_samples=100, noise=0.06, random_state=13)
    rings_X, rings_t = make_circles(n_samples=100, noise=0.05, factor=0.4, random_state=14)

    round_X, stretched_t = make_blobs(n_samples=90, centers=[[-3, 3], [0, 0], [3, -3]], cluster_std=1.0, random_state=15)
    stretched_X = round_X @ np.array([[1.6, 1.2], [-0.3, 0.35]])     # pull the round groups into long tilted shapes

    rng = np.random.default_rng(16)                       # two groups and eight points that belong to neither
    groups_X, groups_t = make_blobs(n_samples=72, centers=[[-3, -1], [3, 1.5]], cluster_std=0.9, random_state=16)
    strange = np.array([[-6.5, 5.5], [6.5, -5.0], [0.0, 6.0], [0.2, -6.0], [-7.0, -5.5], [7.0, 6.0], [0.0, 0.3], [-6.8, 1.0]])
    outliers_X = np.vstack([groups_X, strange])
    outliers_t = np.concatenate([groups_t, -np.ones(len(strange), dtype=int)])

    rng = np.random.default_rng(17)                       # two long thin groups that lie side by side, turned by 45 degrees
    long_a = rng.normal(0, 1, size=(50, 2)) * [2.2, 0.35]
    long_b = rng.normal(0, 1, size=(50, 2)) * [2.2, 0.35] + [0, 2.4]
    turn = np.array([[np.cos(np.pi / 4), np.sin(np.pi / 4)], [-np.sin(np.pi / 4), np.cos(np.pi / 4)]])
    stripes_X = np.vstack([long_a, long_b]) @ turn
    stripes_t = np.repeat([0, 1], 50)

    return {
        "blobs": {"label": "Three round groups", **rows(blobs_X, blobs_t)},
        "uneven": {"label": "Tight and loose groups", **rows(uneven_X, uneven_t)},
        "moons": {"label": "Two half moons", **rows(moons_X, moons_t)},
        "rings": {"label": "A ring around a centre", **rows(rings_X, rings_t)},
        "stretched": {"label": "Three long tilted groups", **rows(stretched_X, stretched_t)},
        "withOutliers": {"label": "Two groups and some strange points", **rows(outliers_X, outliers_t)},
        "stripes": {"label": "Two long groups side by side", **rows(stripes_X, stripes_t)},
    }


def cloud3d():
    """80 points with three inputs that lie close to a tilted flat sheet: for the PCA lesson (three numbers that really hold two)."""
    rng = np.random.default_rng(21)
    along = rng.normal(0, 2.2, size=80)                   # most of the spread: one direction on the sheet
    across = rng.normal(0, 1.0, size=80)                  # less spread: the second direction on the sheet
    off = rng.normal(0, 0.25, size=80)                    # very little spread: away from the sheet
    first = np.array([0.7, 0.6, 0.39])
    second = np.array([-0.5, 0.75, -0.26])
    third = np.cross(first, second)
    X = 5 + np.outer(along, first / np.linalg.norm(first)) + np.outer(across, second / np.linalg.norm(second)) + np.outer(off, third / np.linalg.norm(third))
    return [{"x": round(float(a), 3), "y": round(float(b), 3), "z": round(float(c), 3)} for a, b, c in X]


def many_inputs():
    """Two small tables with many inputs, for the lesson on t-SNE: pictures of data that cannot be drawn directly."""
    from sklearn.datasets import load_digits, make_blobs

    groups_X, groups_t = make_blobs(n_samples=150, n_features=8, centers=3, cluster_std=2.0, random_state=31)

    digits = load_digits()
    rows, truth = [], []
    for digit in range(6):                                 # the first 25 pictures of each of the digits 0 to 5
        chosen = np.where(digits.target == digit)[0][:25]
        rows.extend(digits.data[chosen].astype(int).tolist())
        truth.extend([digit] * len(chosen))

    return {
        "groups8": {"label": "Three groups, 8 inputs", "rows": [[round(float(v), 2) for v in row] for row in groups_X], "truth": [int(t) for t in groups_t]},
        "digits": {"label": "Hand-written digits 0 to 5, 64 inputs", "rows": rows, "truth": truth},
    }


def noisy_moons():
    """Two half moons with much noise: 80 points to train on and 80 held back, for the lesson on training tricks."""
    from sklearn.datasets import make_moons

    X, y = make_moons(n_samples=160, noise=0.3, random_state=7)
    rows = _rows(X, y)                                   # both inputs into 1..9, over all 160 points together
    return {"train": rows[:80], "validation": rows[80:]}


def write(name: str, data) -> None:
    path = OUT_DIR / name
    path.write_text(json.dumps(data, indent=1) + "\n", encoding="utf-8")
    print(f"wrote {path}")


if __name__ == "__main__":
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    write("hours-score.json", hours_score())
    write("wavy.json", wavy())
    write("scores.json", scores())
    write("age-salary.json", age_salary())
    write("classes.json", classes())
    write("clusters.json", clusters())
    write("cloud3d.json", cloud3d())
    write("many-inputs.json", many_inputs())
    write("braking.json", braking())
    write("pass-fail.json", pass_fail())
    write("noisy-moons.json", noisy_moons())
