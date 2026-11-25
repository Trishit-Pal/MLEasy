"""The loop versions must give exactly what NumPy gives, and the math section must calculate right."""
import math

import numpy as np


# numbers of the math section
def math_section_numbers(results: dict) -> None:
    lib = results["library"]
    # 1. adding and scaling
    assert (3 + 1, 1 + 2.5) == (4, 3.5) and (lib["a"] + lib["b"]).tolist() == [4, 3.5]
    assert (2 * 3, 2 * 1) == (6, 2)
    assert (-1 * 3, -1 * 1) == (-3, -1) and math.hypot(-3, -1) == math.hypot(3, 1)   # turned round, same length
    # 2. length
    assert 3 ** 2 + 4 ** 2 == 25 and math.sqrt(25) == 5
    assert 3 ** 2 + 1 ** 2 == 10 and round(math.sqrt(10), 4) == round(np.linalg.norm(lib["a"]), 4) == 3.1623
    # 3. the dot product
    assert (1 * 4, 2 * 5, 3 * 6) == (4, 10, 18) and 4 + 10 + 18 == 32 == np.dot([1, 2, 3], [4, 5, 6])
    assert 3 * 1 + 1 * 2.5 == lib["a"] @ lib["b"] == 5.5
    assert (5 * 3, 1 * 80, -0.5 * 10) == (15, 80, -5) and 15 + 80 - 5 == 90 and 90 + 20 == 110
    assert np.dot([5, 1, -0.5], [3, 80, 10]) + 20 == 110
    # 4. a matrix and its shape
    X = lib["X"]
    assert X.shape == (3, 2) and X[2 - 1, 1 - 1] == 3 and X.size == 3 * 2 == 6
    assert X[3 - 1].tolist() == [5, 6] and X[:, 2 - 1].tolist() == [2, 4, 6]
    # 5. a matrix times a vector
    assert (1 * 10 + 2 * 1, 3 * 10 + 4 * 1, 5 * 10 + 6 * 1) == (10 + 2, 30 + 4, 50 + 6) == (12, 34, 56)
    assert (X @ lib["w"]).tolist() == [12, 34, 56]
    # 6. a matrix times a matrix, column by column
    A, B = lib["A"], lib["B"]
    assert B[:, 0].tolist() == [5, 7] and B[:, 1].tolist() == [6, 8]
    assert (A @ B[:, 0]).tolist() == [19, 43] and (A @ B[:, 1]).tolist() == [22, 50]
    assert (1 * 5, 2 * 7, 3 * 5, 4 * 7) == (5, 14, 15, 28) and 5 + 14 == 19 and 15 + 28 == 43
    assert (1 * 6, 2 * 8, 3 * 6, 4 * 8) == (6, 16, 18, 32) and 6 + 16 == 22 and 18 + 32 == 50
    # 7. the transpose
    assert X.T.shape == (2, 3) and X.T[:, 0].tolist() == X[0].tolist() == [1, 2]
    assert X[2 - 1, 1 - 1] == X.T[1 - 1, 2 - 1] == 3


def check(results: dict) -> None:
    math_section_numbers(results)
    ours, theirs = results["scratch"], results["library"]
    assert np.allclose(ours["add"](ours["a"], ours["b"]), theirs["a"] + theirs["b"]), "vector sum differs"
    assert np.isclose(ours["dot"](ours["a"], ours["b"]), theirs["a"] @ theirs["b"]), "dot product differs"
    assert np.isclose(ours["length"](ours["a"]), np.linalg.norm(theirs["a"])), "length differs"
    assert np.allclose(ours["matrix_times_vector"](ours["X"], ours["w"]), theirs["X"] @ theirs["w"]), "matrix times vector differs"
    assert np.allclose(ours["matrix_times_matrix"](ours["A"], ours["B"]), theirs["A"] @ theirs["B"]), "matrix times matrix differs"
    assert np.allclose(ours["transpose"](ours["X"]), theirs["X"].T), "transpose differs"
