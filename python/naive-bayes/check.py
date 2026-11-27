"""The from-scratch naive Bayes, scikit-learn and the browser graph must agree."""
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]


# numbers of the math section
def math_section_numbers(results: dict) -> None:
    scratch, library = results["scratch"], results["library"]
    ln = np.log
    # 1. Bayes' rule with the counts of 100 emails
    assert 30 / 40 == 0.75 and 6 / 60 == 0.10 and 40 / 100 == 0.4 and 60 / 100 == 0.6
    assert round(0.4 * 0.75, 10) == 0.30 and round(0.6 * 0.10, 10) == 0.06
    assert round(0.30 / (0.30 + 0.06), 2) == 0.83 == round(30 / 36, 2) and 30 + 6 == 36
    assert round((40 * 0.75 + 60 * 0.10) / 100, 10) == 36 / 100                    # the bottom: the sum over groups
    # 2. the naive step: free and meeting
    assert 2 / 40 == 0.05 and 24 / 60 == 0.40
    assert round(0.4 * 0.75 * 0.05, 10) == 0.015 and round(0.6 * 0.10 * 0.40, 10) == 0.024
    assert round(0.015 / (0.015 + 0.024), 2) == 0.38
    # 3. Laplace smoothing: prize in normal emails; the two shares still add up to 1
    assert round((0 + 1) / (60 + 2), 3) == 0.016 and (0 + 1) / 62 + (60 + 1) / 62 == 1
    # 4. the bell curve of group 0, first input, at x = 5 (the numbers of the code and the playground)
    m, s = scratch["centre"][0, 0], scratch["spread"][0, 0]
    assert (round(m, 1), round(s, 2)) == (3.0, 1.29)
    assert round((5 - 3.0) / 1.29, 2) == 1.55 and round(-0.5 * 1.55 ** 2, 2) == -1.20 and round(np.exp(-1.20), 2) == 0.30
    assert round(np.sqrt(2 * np.pi), 3) == 2.507 and round(1.29 * 2.507, 2) == 3.23 and round(0.30 / 3.23, 3) == 0.093
    assert round(scratch["bell_curve"](5.0, m, s), 4) == 0.0927
    # 4. the spread divides by n, as scikit-learn does, plus var_smoothing (about 0.000000004 here)
    points, group = scratch["points"], scratch["group"]
    assert np.allclose(scratch["spread"][0], points[group == 0].std(axis=0, ddof=0))
    model = library["model"]
    assert round(model.epsilon_, 9) == 0.000000004 and np.allclose(model.var_ - scratch["spread"] ** 2, model.epsilon_)
    assert model.var_smoothing == 0.000000001 and np.isclose(model.epsilon_, 0.000000001 * points.var(axis=0).max())
    assert round(points[group == 0, 0].std(ddof=1), 2) == 1.31                     # dividing by n - 1 would differ
    # 5. the log form: the sums for free and meeting, and a product that is too small for the computer
    assert [round(ln(v), 3) for v in (0.4, 0.75, 0.05)] == [-0.916, -0.288, -2.996]
    assert round(-0.916 - 0.288 - 2.996, 3) == -4.200 == round(ln(0.015), 3)
    assert [round(ln(v), 3) for v in (0.6, 0.10, 0.40)] == [-0.511, -2.303, -0.916]
    assert round(-0.511 - 2.303 - 0.916, 3) == -3.730 == round(ln(0.024), 3)
    assert 0.1 ** 400 == 0.0 and np.prod(np.full(400, 0.1)) == 0.0          # a 1 after 399 zeros: stored as 0
    assert round(400 * ln(0.1), 1) == -921.0 == round(np.sum(ln(np.full(400, 0.1))), 1)
    fits = scratch["bell_curve"](np.array([5.0, 5.0]), scratch["centre"], scratch["spread"])
    assert np.allclose(model.predict_joint_log_proba([[5.0, 5.0]])[0], ln(scratch["share"]) + ln(fits).sum(axis=1))


def check(results: dict) -> None:
    math_section_numbers(results)
    scratch, library, text = results["scratch"], results["library"], results["text_example"]

    # the snippets use the "overlap" dataset of the graph
    saved = json.loads((ROOT / "src" / "data" / "datasets" / "classes.json").read_text(encoding="utf-8"))["overlap"]["points"]
    assert np.allclose(scratch["points"], [[p["x"], p["y"]] for p in saved]), "the snippet's data is not the graph's data"
    assert list(scratch["group"]) == [p["label"] for p in saved], "the snippet's groups are not the graph's groups"

    # what the model learned
    model = library["model"]
    assert np.allclose(scratch["share"], model.class_prior_), "shares differ"
    assert np.allclose(scratch["centre"], model.theta_), "centres differ"
    assert np.allclose(scratch["spread"], np.sqrt(model.var_), atol=1e-6), "spreads differ"

    # the chances, against scikit-learn and against the reference that the graph is tested with
    assert np.allclose(scratch["chances"], model.predict_proba(scratch["new_points"]), atol=1e-6), "chances differ from scikit-learn"
    expected = json.loads((ROOT / "tests" / "fixtures" / "classification.json").read_text(encoding="utf-8"))["bayes"]
    at_5_5 = expected["overlap"]["chances"][expected["probes"].index([5.0, 5.0])]
    assert np.allclose(scratch["chances"][0], at_5_5, atol=1e-6), "chances at (5, 5) differ from the reference used by the graph"
    assert abs(scratch["accuracy"] - expected["overlap"]["accuracy"]) < 1e-9, "accuracy differs from the reference"

    # the text example sorts its four new messages sensibly
    answers = list(text["model"].predict(text["counter"].transform(text["new_messages"])))
    assert answers[:2] == ["spam", "normal"], "the two clear messages were sorted wrongly"
    assert np.allclose(text["chances"].sum(axis=1), 1.0)
