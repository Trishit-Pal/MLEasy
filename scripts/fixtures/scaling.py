"""Reference numbers for the feature scaling lesson: the two scalers and a two-input linear regression."""
import numpy as np
from sklearn.linear_model import LinearRegression

from .common import floats, load


def scaling():
    from sklearn.preprocessing import MinMaxScaler, StandardScaler

    rows = load("age-salary.json")
    X = np.array([[r["age"], r["salary"]] for r in rows])
    y = np.array([r["spend"] for r in rows])

    out = {}
    for name, scaler in (("none", None), ("minmax", MinMaxScaler()), ("standard", StandardScaler())):
        Xs = X if scaler is None else scaler.fit_transform(X)
        model = LinearRegression().fit(Xs, y)
        loss = float(np.mean((model.predict(Xs) - y) ** 2))
        centred = Xs - Xs.mean(axis=0)
        curvature = np.linalg.eigvalsh(2 / len(y) * centred.T @ centred)   # steepness of the loss in its two main directions
        out[name] = {
            "firstRow": floats(Xs[0]),
            "weights": floats(model.coef_),
            "bestLoss": loss,
            "flattest": float(curvature[0]),
            "steepest": float(curvature[1]),
        }
    return out
