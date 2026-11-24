"""Reference values of the bell curve (normal distribution) from SciPy."""


def probability():
    from scipy.stats import norm

    cases = [(0.0, 0.0, 1.0), (1.0, 0.0, 1.0), (-1.96, 0.0, 1.0), (1.0, 2.0, 0.5), (170.0, 165.0, 7.0), (-3.2, 1.0, 2.5)]
    points = [{"x": x, "mean": m, "sd": s, "pdf": float(norm.pdf(x, m, s)), "cdf": float(norm.cdf(x, m, s))} for x, m, s in cases]
    between = [
        {"a": a, "b": b, "mean": m, "sd": s, "probability": float(norm.cdf(b, m, s) - norm.cdf(a, m, s))}
        for a, b, m, s in [(-1, 1, 0, 1), (-2, 2, 0, 1), (-3, 3, 0, 1), (160, 175, 165, 7), (0.5, 0.6, 0, 1)]
    ]
    return {"points": points, "between": between}
