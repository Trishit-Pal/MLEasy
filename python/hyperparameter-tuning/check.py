"""The hand-written grid search and scikit-learn's GridSearchCV must choose the same settings."""
import math

from sklearn.base import clone
from sklearn.linear_model import Ridge
from sklearn.model_selection import GridSearchCV


class CountedRidge(Ridge):
    """A ridge model that counts how often any copy of it is trained."""
    fits = 0

    def fit(self, X, y, sample_weight=None):
        CountedRidge.fits += 1
        return super().fit(X, y, sample_weight)


# numbers of the math section
def math_section_numbers(results: dict) -> None:
    library = results["library"]
    degrees, ridges = [1, 3, 5, 7, 9, 12], [0.0001, 0.01, 1, 100]
    assert results["scratch"]["degrees"] == degrees and results["scratch"]["ridges"] == ridges   # the grid of the code
    # 1. the number of tries in a grid
    assert 3 * 3 == 9 and len(degrees) * len(ridges) == 6 * 4 == 24 == len(library["grid"].cv_results_["params"])
    assert 5 * 5 == 25 and 25 * 25 == 625 == 5 * 5 * 5 * 5
    # 2. cross-validation: the score of one try, and the number of models
    assert 8 + 11 + 9 + 14 + 8 == 50 and 50 / 5 == 10
    assert 24 * 5 == 120 and 120 + 1 == 121 and 24 * 1 == 24
    assert library["grid"].n_splits_ == 1                     # the code: one fixed validation group, no refit
    CountedRidge.fits = 0
    model = clone(library["model"]).set_params(ridge=CountedRidge())
    X, y = library["X"][:30], library["y"][:30]
    GridSearchCV(model, {"powers__degree": degrees, "ridge__alpha": ridges}, cv=5).fit(X, y)
    assert CountedRidge.fits == 121                            # 24 tries x 5 folds, and one refit at the end
    # 4. the log scale: powers -4 to 3
    values = [10 ** p for p in range(-4, 4)]
    assert 3 - (-4) + 1 == 8 == len(values) and [round(v, 4) for v in values][:4] == [0.0001, 0.001, 0.01, 0.1]
    assert round(10 * 0.0001, 10) == 0.001 and values[-1] == 1000
    assert sum(v < 1 for v in values) == 4 and sum(v < 1 for v in (0, 250, 500, 750, 1000)) == 1


def check(results: dict) -> None:
    math_section_numbers(results)
    loss, degree, ridge = results["scratch"]["best_grid"]
    grid = results["library"]["grid"]
    assert degree == grid.best_params_["powers__degree"], "grid search chose a different degree than scikit-learn"
    assert ridge == grid.best_params_["ridge__alpha"], "grid search chose a different ridge strength than scikit-learn"
    assert math.isclose(loss, -grid.best_score_, rel_tol=1e-6), f"best validation loss {loss} vs scikit-learn {-grid.best_score_}"
