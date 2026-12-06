"""The from-scratch curve fits, scikit-learn's, and the reference used by the browser graph must agree."""
import json
import math
from pathlib import Path

FIXTURE = Path(__file__).resolve().parents[2] / "tests" / "fixtures" / "core.json"
RELATIVE_TOLERANCE = 1e-4   # a degree-9 fit is numerically delicate; four matching digits is plenty
# training and test loss that the playground shows for these degrees (15 training points, the first split),
# as overfittingState.ts works them out
PLAYGROUND = {
    1: (37.397870225017144, 58.630659426538),
    3: (6.042425671022012, 13.285215053473289),
    5: (5.643616770644187, 9.735069097609095),
    9: (1.9495271822641353, 1122.3761839655954),
    12: (1.0245289135805833, 8749549.919601437),
}


# numbers of the math section
def math_section_numbers() -> None:
    # 1. a curve of degree 2 with b = 1, w1 = 2, w2 = 3, at x = 2; the number of parameters
    assert 2 * 2 == 4 and 3 * 2 ** 2 == 12 and 1 + 4 + 12 == 17 == 1 + 2 * 2 + 3 * 2 ** 2
    assert 2 + 1 == 3 and 1 + 1 == 2 and 9 + 1 == 10
    # 2. the line through (1, 3) and (3, 7) is y = 2x + 1; it is judged on (2, 4) and (4, 10)
    assert 2 * 1 + 1 == 3 and 2 * 3 + 1 == 7 and 3 - 3 == 0 and 7 - 7 == 0 and (0 + 0) / 2 == 0
    assert 2 * 2 + 1 == 5 and 2 * 4 + 1 == 9 and 5 - 4 == 1 and 9 - 10 == -1
    assert (1 ** 2 + (-1) ** 2) / 2 == 1
    # 5. the table of the playground, and the gap between the two losses
    table = {degree: (round(train, 2), round(test, 2)) for degree, (train, test) in PLAYGROUND.items()}
    assert table[1] == (37.40, 58.63) and table[3] == (6.04, 13.29) and table[5] == (5.64, 9.74)
    assert table[9][0] == 1.95 and round(PLAYGROUND[9][1]) == 1122
    assert table[12][0] == 1.02 and PLAYGROUND[12][1] > 2_000_000                       # "several million"
    assert min(PLAYGROUND, key=lambda degree: PLAYGROUND[degree][1]) == 5                  # the lowest test loss
    assert round(58.63 - 37.40, 2) == 21.23 and round(13.29 - 6.04, 2) == 7.25 and round(9.74 - 5.64, 2) == 4.10
    assert round(PLAYGROUND[9][1], 2) == 1122.38 and round(1122.38 - 1.95, 2) == 1120.43
    assert round(PLAYGROUND[9][1] - PLAYGROUND[9][0], 2) == 1120.43
    # the playground keeps 10 test points
    playground = (Path(__file__).resolve().parents[2] / "src" / "playgrounds" / "overfittingState.ts").read_text(encoding="utf-8")
    assert "export const TEST_COUNT = 10;" in playground


def check(results: dict) -> None:
    math_section_numbers()
    ours, theirs = results["scratch"]["losses"], results["library"]["losses"]
    reference = json.loads(FIXTURE.read_text(encoding="utf-8"))["poly"]
    for degree in (1, 3, 9):
        for position, name in enumerate(("trainMse", "testMse")):
            a, b, c = ours[degree][position], theirs[degree][position], reference[str(degree)][name]
            assert math.isclose(a, b, rel_tol=RELATIVE_TOLERANCE), f"degree {degree} {name}: scratch {a} vs scikit-learn {b}"
            assert math.isclose(a, c, rel_tol=RELATIVE_TOLERANCE), f"degree {degree} {name}: scratch {a} vs reference {c}"

    # Verify Step 6 bias-variance decomposition arithmetic: (E[f_hat] - f)^2 + Var + noise
    for pred_mean, var, expected in ((8.0, 0.25, 5.25), (9.8, 3.20, 4.24), (9.5, 0.60, 1.85)):
        bias_sq = (pred_mean - 10.0) ** 2
        assert math.isclose(bias_sq + var + 1.0, expected, rel_tol=RELATIVE_TOLERANCE)
