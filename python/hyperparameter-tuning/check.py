"""The hand-written grid search and scikit-learn's GridSearchCV must choose the same settings."""
import math


def check(results: dict) -> None:
    loss, degree, ridge = results["scratch"]["best_grid"]
    grid = results["library"]["grid"]
    assert degree == grid.best_params_["powers__degree"], "grid search chose a different degree than scikit-learn"
    assert ridge == grid.best_params_["ridge__alpha"], "grid search chose a different ridge strength than scikit-learn"
    assert math.isclose(loss, -grid.best_score_, rel_tol=1e-6), f"best validation loss {loss} vs scikit-learn {-grid.best_score_}"
