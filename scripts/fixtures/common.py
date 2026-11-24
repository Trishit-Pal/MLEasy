"""What several generators share: the folders, reading a dataset, plain floats, and writing a fixture."""
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
DATASETS = ROOT / "src" / "data" / "datasets"
FIXTURES = ROOT / "tests" / "fixtures"


def load(name: str):
    """One dataset file of src/data/datasets, as Python lists and dicts."""
    return json.loads((DATASETS / name).read_text(encoding="utf-8"))


def floats(values) -> list:
    """Plain Python floats, so json.dumps can write them."""
    return [float(v) for v in values]


def labelled(points):
    """The inputs (x, y) and the labels of a list of labelled points."""
    return np.array([[p["x"], p["y"]] for p in points]), np.array([p["label"] for p in points])


def write(name: str, data: dict) -> None:
    path = FIXTURES / name
    path.write_text(json.dumps(data, indent=1) + "\n", encoding="utf-8")
    print(f"wrote {path}")
