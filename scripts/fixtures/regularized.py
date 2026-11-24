"""Ridge, lasso and elastic net on a degree 9 curve through the first 15 points of the wavy data."""
import numpy as np

from .common import floats, load


def regularized():
    from sklearn.linear_model import ElasticNet, Lasso, Ridge

    data = load("wavy.json")[:15]
    x = np.array([p["x"] for p in data])
    y = np.array([p["y"] for p in data])
    t = 2 * (x - x.min()) / (x.max() - x.min()) - 1                 # squeezed into -1..1, as in the browser
    table = np.column_stack([t ** power for power in range(1, 10)])
    table = (table - table.mean(axis=0)) / table.std(axis=0)        # every column: mean 0, spread 1

    def numbers(model):
        model.fit(table, y)
        return {"weights": floats(model.coef_), "intercept": float(model.intercept_)}

    exact = {"max_iter": 1_000_000, "tol": 1e-12}
    return {
        "ridge": {str(alpha): numbers(Ridge(alpha=alpha)) for alpha in (0.01, 1.0, 100.0)},
        "lasso": {str(alpha): numbers(Lasso(alpha=alpha, **exact)) for alpha in (0.01, 0.1, 1.0, 5.0)},
        "elastic": {str(alpha): numbers(ElasticNet(alpha=alpha, l1_ratio=0.5, **exact)) for alpha in (0.01, 0.1, 1.0)},
    }
