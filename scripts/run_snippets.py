"""Runs the Python snippets shown on the site and saves what they print.

    node scripts/py.mjs scripts/run_snippets.py                 run every snippet, save its output next to it
    node scripts/py.mjs scripts/run_snippets.py --check         run again and fail if anything changed or disagrees
    node scripts/py.mjs scripts/run_snippets.py gradient-descent   only the folders whose name contains this text

The site shows the saved *.out.txt files, so the output on a page always comes from a real run.
Each topic folder python/<topic>/ holds one or more snippet files (usually scratch.py and library.py).
An optional check.py defines check(results), where results maps each file name without ".py"
to the variables that file left behind. It must assert that the from-scratch and library answers agree.
"""
import contextlib
import importlib.util
import io
import math
import re
import runpy
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SNIPPETS = ROOT / "python"
NOT_SNIPPET_FOLDERS = {"datasets"}
NUMBER = re.compile(r"[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?")
RELATIVE_TOLERANCE = 1e-6
ABSOLUTE_TOLERANCE = 1e-9


def run(script: Path) -> str:
    """Runs one snippet as a learner would and returns what it prints."""
    result = subprocess.run([sys.executable, str(script)], capture_output=True, text=True, cwd=script.parent)
    if result.returncode != 0:
        raise RuntimeError(f"{script.relative_to(ROOT)} failed:\n{result.stderr}")
    return result.stdout


def same_output(saved: str, fresh: str) -> bool:
    """Text must match exactly; numbers may differ by a hair (another machine or library build)."""
    if NUMBER.sub("#", saved) != NUMBER.sub("#", fresh):
        return False
    pairs = zip(NUMBER.findall(saved), NUMBER.findall(fresh))
    return all(math.isclose(float(a), float(b), rel_tol=RELATIVE_TOLERANCE, abs_tol=ABSOLUTE_TOLERANCE) for a, b in pairs)


def final_globals(script: Path) -> dict:
    with contextlib.redirect_stdout(io.StringIO()):
        return runpy.run_path(str(script))


def agreement_check(folder: Path, scripts: list[Path]) -> None:
    check_file = folder / "check.py"
    if not check_file.exists():
        return
    spec = importlib.util.spec_from_file_location(f"check_{folder.name.replace('-', '_')}", check_file)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.check({script.stem: final_globals(script) for script in scripts})


def main() -> int:
    is_check = "--check" in sys.argv
    wanted = [arg for arg in sys.argv[1:] if not arg.startswith("--")]
    problems = []
    folders = sorted(
        f for f in SNIPPETS.iterdir()
        if f.is_dir() and f.name not in NOT_SNIPPET_FOLDERS and (not wanted or any(text in f.name for text in wanted))
    )

    for folder in folders:
        problems_before = len(problems)
        scripts = sorted(s for s in folder.glob("*.py") if s.name != "check.py")
        try:
            for script in scripts:
                saved_path = script.with_suffix(".out.txt")
                fresh = run(script)
                if not is_check:
                    saved_path.write_text(fresh, encoding="utf-8", newline="\n")
                elif not saved_path.exists():
                    problems.append(f"{saved_path.relative_to(ROOT)} is missing. Run without --check first.")
                elif not same_output(saved_path.read_text(encoding="utf-8"), fresh):
                    problems.append(f"{saved_path.relative_to(ROOT)} does not match a fresh run of {script.name}.")
            agreement_check(folder, scripts)
            if len(problems) == problems_before:
                print(f"OK {folder.name}")
        except (AssertionError, RuntimeError) as error:
            problems.append(f"{folder.name}: {error}")

    for problem in problems:
        print(f"FAIL {problem}", file=sys.stderr)
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
