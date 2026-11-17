"""Writes reference answers from scikit-learn and NumPy for the TypeScript tests.

Run from the project root:  .venv/Scripts/python scripts/make_fixtures.py

The browser algorithms in src/ml/ must agree with these numbers (see tests/ml/).
"""
import json
from pathlib import Path

import numpy as np
from sklearn.linear_model import LinearRegression

ROOT = Path(__file__).resolve().parents[1]
DATASETS = ROOT / "src" / "data" / "datasets"
FIXTURES = ROOT / "tests" / "fixtures"


def linear_regression():
    points = json.loads((DATASETS / "hours-score.json").read_text(encoding="utf-8"))
    x = np.array([p["x"] for p in points])
    y = np.array([p["y"] for p in points])
    n = len(x)

    model = LinearRegression().fit(x.reshape(-1, 1), y)
    w_exact, b_exact = float(model.coef_[0]), float(model.intercept_)
    mse_exact = float(np.mean((w_exact * x + b_exact - y) ** 2))

    # gradient at the starting line w = 0, b = 0
    error = 0.0 * x + 0.0 - y
    grad_at_zero = {"dw": float(2 / n * np.sum(error * x)), "db": float(2 / n * np.sum(error))}

    # plain gradient descent, the same loop the site teaches
    learning_rate, steps = 0.05, 2000
    w, b = 0.0, 0.0
    for _ in range(steps):
        error = w * x + b - y
        w, b = w - learning_rate * (2 / n) * np.sum(error * x), b - learning_rate * (2 / n) * np.sum(error)

    # the same fit after scaling x and y to mean 0 and spread 1
    xs = (x - x.mean()) / x.std()
    ys = (y - y.mean()) / y.std()
    scaled = LinearRegression().fit(xs.reshape(-1, 1), ys)

    return {
        "exact": {"w": w_exact, "b": b_exact, "mse": mse_exact},
        "gradAtZero": grad_at_zero,
        "gd": {"learningRate": learning_rate, "steps": steps, "w": float(w), "b": float(b)},
        "standardized": {"w": float(scaled.coef_[0]), "b": float(scaled.intercept_)},
    }


if __name__ == "__main__":
    FIXTURES.mkdir(parents=True, exist_ok=True)
    path = FIXTURES / "linear-regression.json"
    path.write_text(json.dumps(linear_regression(), indent=1) + "\n", encoding="utf-8")
    print(f"wrote {path}")
