"""The from-scratch five folds and scikit-learn's cross_val_score use the same folds, so they must agree."""
import math

import numpy as np
from sklearn.model_selection import train_test_split

TOLERANCE = 1e-9
# the five fold losses that the playground shows (k = 5, the first shuffle), as splitState.ts works them out
PLAYGROUND_FOLDS = [3.053451451307195, 13.008849762094378, 20.702774591401756, 16.443116581367793, 21.47781710197422]


# numbers of the math section
def math_section_numbers() -> None:
    # 1. the size of the two groups
    assert round(0.3 * 30) == 9 and 30 - 9 == 21
    assert round(0.1 * 30) == 3                                      # "Only 3 students are tested" (Try this)
    rows = np.arange(30)
    train_rows, test_rows = train_test_split(rows, test_size=0.21, random_state=0)
    assert round(0.21 * 30, 10) == 6.3 and len(test_rows) == 7 and len(train_rows) == 23 == 30 - 7
    # 2. the two losses: the best line through (1, 3), (2, 4), (3, 8) is y = 2.5 x
    slope, intercept = np.polyfit([1, 2, 3], [3, 4, 8], 1)
    assert round(slope, 10) == 2.5 and round(intercept, 10) == 0
    assert [2.5 * x for x in (1, 2, 3)] == [2.5, 5, 7.5]
    assert [2.5 - 3, 5 - 4, 7.5 - 8] == [-0.5, 1, -0.5] and [0.5 ** 2, 1 ** 2] == [0.25, 1]
    assert 0.25 + 1 + 0.25 == 1.5 and 1.5 / 3 == 0.5
    assert [2.5 * x for x in (4, 5)] == [10, 12.5] and [10 - 9, 12.5 - 14] == [1, -1.5]
    assert 1.5 ** 2 == 2.25 and 1 + 2.25 == 3.25 and 3.25 / 2 == 1.625
    # 4. cross-validation: the playground's five folds, rounded as the text shows them
    shown = [round(loss, 1) for loss in PLAYGROUND_FOLDS]
    assert shown == [3.1, 13.0, 20.7, 16.4, 21.5]
    assert round(sum(shown), 10) == 74.7 and round(74.7 / 5, 10) == 14.94
    assert round(np.mean(PLAYGROUND_FOLDS), 1) == 14.9
    assert 30 / 5 == 6                                               # each of the 5 folds has 6 students
    # 5. the spread of the fold losses (dividing by k, as np.std does; and by k - 1)
    distances = [round(loss - 14.9, 10) for loss in shown]
    assert distances == [-11.8, -1.9, 5.8, 1.5, 6.6]
    squares = [round(d ** 2, 10) for d in distances]
    assert squares == [139.24, 3.61, 33.64, 2.25, 43.56] and round(sum(squares), 10) == 222.3
    assert round(222.3 / 5, 10) == 44.46 and round(math.sqrt(44.46), 2) == 6.67
    assert round(float(np.std(PLAYGROUND_FOLDS)), 1) == 6.7          # the unrounded fold losses agree
    assert round(math.sqrt(222.3 / 4), 2) == 7.45 and round(float(np.std(PLAYGROUND_FOLDS, ddof=1)), 1) == 7.5


def check(results: dict) -> None:
    math_section_numbers()
    ours = np.array(results["scratch"]["fold_losses"])
    theirs = np.array(results["library"]["fold_losses"])
    assert np.allclose(ours, theirs, atol=TOLERANCE), f"fold losses differ: scratch {ours} vs scikit-learn {theirs}"
