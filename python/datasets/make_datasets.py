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


if __name__ == "__main__":
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    path = OUT_DIR / "hours-score.json"
    path.write_text(json.dumps(hours_score(), indent=1) + "\n", encoding="utf-8")
    print(f"wrote {path}")
