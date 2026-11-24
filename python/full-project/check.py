"""The project must teach what the lesson says, and the saved results must be the ones the playground reads."""
import csv
import json
import math
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).parent
ROOT = HERE.parents[1]
STEPS = 9


def check(results: dict) -> None:
    project = results["project"]

    # the table: 2,000 customers, a copy for the website, some empty cells, about a quarter who left
    table = (HERE / "customers.csv").read_bytes()
    assert (ROOT / "public" / "downloads" / "customers.csv").read_bytes() == table, "the download is not the same table"

    # a learner who runs make_data.py in their own folder (here: <tmp>/home/Downloads) gets the same table there,
    # and nothing is written outside that folder, even when a folder called Public sits two levels up
    # (like C:\Users\Public on Windows or /Users/Public on a Mac)
    with tempfile.TemporaryDirectory() as tmp:
        learner = Path(tmp) / "home" / "Downloads"
        learner.mkdir(parents=True)
        (Path(tmp) / "Public").mkdir()
        shutil.copy(HERE / "make_data.py", learner)
        subprocess.run([sys.executable, "make_data.py"], cwd=learner, check=True, capture_output=True)
        assert (learner / "customers.csv").read_bytes() == table, "make_data.py made another table"
        assert sorted(p.name for p in Path(tmp).rglob("*")) == ["Downloads", "Public", "customers.csv", "home", "make_data.py"], \
            "make_data.py wrote outside the learner's folder"
    with open(HERE / "customers.csv", newline="", encoding="utf-8") as file:
        rows = list(csv.DictReader(file))
    assert len(rows) == 2000 and len(rows[0]) == 12
    for column in ("age", "payment", "hours_used_last_month"):
        assert any(row[column] == "" for row in rows), f"no empty cells in {column}"
    share_left = sum(row["left"] == "yes" for row in rows) / len(rows)
    assert 0.15 < share_left < 0.35

    # the lesson shows project.py step by step: the code and the output must cut into the same steps
    code = (HERE / "project.py").read_text(encoding="utf-8")
    output = (HERE / "project.out.txt").read_text(encoding="utf-8")
    code_steps = re.findall(r"^# ==== Step (\d+):", code, re.M)
    output_steps = re.findall(r"^Step (\d+):", output, re.M)
    assert code_steps == output_steps == [str(i) for i in range(1, STEPS + 1)], (code_steps, output_steps)

    # the baseline is beaten clearly, but no model is perfect; the leaking column makes the score far too good
    saved = json.loads((HERE / "results.json").read_text(encoding="utf-8"))
    baseline = saved["baseline"]
    assert abs(baseline - (1 - share_left)) < 0.02
    for model in saved["models"]:
        mean = sum(model["folds"]) / len(model["folds"])
        assert baseline + 0.03 < mean < 0.95, model["name"]
    leak = saved["leak"]
    assert sum(leak["with"]) / 5 > sum(leak["without"]) / 5 + 0.08
    assert saved["test"]["accuracy"] > saved["test"]["baseline"] + 0.03

    # the saved test answers: finite chances, and the 0.5 confusion matrix of the rounded chances is the printed one
    labels, chances = saved["test"]["labels"], saved["test"]["chances"]
    assert len(labels) == len(chances) == 500
    assert all(math.isfinite(c) and 0 <= c <= 1 for c in chances)
    said = [c >= 0.5 for c in chances]
    counts = {
        "tp": sum(s and y == 1 for s, y in zip(said, labels)),
        "fp": sum(s and y == 0 for s, y in zip(said, labels)),
        "fn": sum(not s and y == 1 for s, y in zip(said, labels)),
        "tn": sum(not s and y == 0 for s, y in zip(said, labels)),
    }
    assert counts == saved["test"]["at_half"] == project["at_half"], (counts, saved["test"]["at_half"])
    printed = "true positives = {tp}, false positives = {fp}, false negatives = {fn}, true negatives = {tn}"
    assert printed.format(**counts) in output
