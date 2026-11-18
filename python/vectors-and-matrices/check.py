"""The loop versions must give exactly what NumPy gives."""
import numpy as np


def check(results: dict) -> None:
    ours, theirs = results["scratch"], results["library"]
    assert np.allclose(ours["add"](ours["a"], ours["b"]), theirs["a"] + theirs["b"]), "vector sum differs"
    assert np.isclose(ours["dot"](ours["a"], ours["b"]), theirs["a"] @ theirs["b"]), "dot product differs"
    assert np.isclose(ours["length"](ours["a"]), np.linalg.norm(theirs["a"])), "length differs"
    assert np.allclose(ours["matrix_times_vector"](ours["X"], ours["w"]), theirs["X"] @ theirs["w"]), "matrix times vector differs"
    assert np.allclose(ours["matrix_times_matrix"](ours["A"], ours["B"]), theirs["A"] @ theirs["B"]), "matrix times matrix differs"
    assert np.allclose(ours["transpose"](ours["X"]), theirs["X"].T), "transpose differs"
