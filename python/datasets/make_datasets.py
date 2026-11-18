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
