"""Polynomial fits of the stopping-distance data, with coefficients for plain x (lowest power first)."""
import numpy as np

from .common import floats, load


def regression():
    from numpy.polynomial import polynomial as P

    data = load("braking.json")
    x = np.array([p["x"] for p in data])
    y = np.array([p["y"] for p in data])
    fits = {}
    for degree in (1, 2, 3):
        coefficients = P.polyfit(x, y, degree)
        loss = float(np.mean((P.polyval(x, coefficients) - y) ** 2))
        fits[str(degree)] = {"coefficients": floats(coefficients), "loss": loss, "at130": float(P.polyval(130.0, coefficients))}
    return {"braking": fits}
