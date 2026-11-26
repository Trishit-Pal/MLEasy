"""The from-scratch AdaGrad and RMSProp walks must end exactly where PyTorch's do."""
import numpy as np

TOLERANCE = 1e-9


# numbers of the math section
def math_section_numbers(results: dict) -> None:
    def r(value, digits=10):
        return round(value, digits)

    gradient = results["scratch"]["gradient"]
    # 1. the gradient at the start and plain gradient descent with 0.1
    g = gradient(np.array([-4.5, 1.5]))
    assert list(g) == [-4.5, 30] and r(0.1 * 4.5) == 0.45 and r(0.1 * 30) == 3 and 1.5 - 3 == -1.5
    # 2. AdaGrad: dividing by the own size leaves the sign; the size is the root of the square
    assert 30 / 30 == 1 and -4.5 / 4.5 == -1 and 30 ** 2 == 900 and np.sqrt(900) == 30
    # the first step (table)
    assert r(4.5 ** 2) == 20.25 and np.sqrt(20.25) == 4.5 and r(0.1 * -1) == -0.1
    assert r(-4.5 + 0.1) == -4.4 and r(1.5 - 0.1) == 1.4
    # the second step
    g2 = gradient(np.array([-4.4, 1.4]))
    assert r(g2[0]) == -4.4 and r(g2[1]) == 28
    assert r(20.25 + 4.4 ** 2) == 39.61 and r(4.4 ** 2) == 19.36 and 900 + 28 ** 2 == 1684 and 28 ** 2 == 784
    assert round(np.sqrt(39.61), 2) == 6.29 and round(np.sqrt(1684), 2) == 41.04
    assert round(0.1 * 4.4 / np.sqrt(39.61), 3) == 0.070 and round(0.1 * 28 / np.sqrt(1684), 3) == 0.068
    assert [round(0.1 / np.sqrt(t), 3) for t in (1, 2, 3, 4, 100)] == [0.1, 0.071, 0.058, 0.05, 0.01]
    # 3. RMSProp: written out for three steps, and the table for a gradient that is always 4
    rho, squares = 0.9, (16.0, 16.0, 16.0)
    memory, memories = 0.0, []
    for square in squares:
        memory = rho * memory + (1 - rho) * square
        memories.append(memory)
    g1s, g2s, g3s = squares
    assert r(memories[0]) == r((1 - rho) * g1s)
    assert r(memories[2]) == r((1 - rho) * (rho ** 2 * g1s + rho * g2s + g3s))
    assert r(0.81 + 0.9 + 1) == 2.71 and r(0.1 * 2.71 * 16) == 4.336 == r(memories[2]) and round(4.336, 2) == 4.34
    memory, rows = 0.0, []
    for _ in range(5):
        memory = 0.9 * memory + 0.1 * 16
        rows.append((round(memory, 2), round(np.sqrt(memory), 2), round(0.1 * 4 / np.sqrt(memory), 3)))
    assert rows == [(1.6, 1.26, 0.316), (3.04, 1.74, 0.229), (4.34, 2.08, 0.192), (5.5, 2.35, 0.171), (6.55, 2.56, 0.156)]
    assert 0.1 * 4 / 4 == 0.1
    # 4. the small number: 0.00000001 in RMSProp, 0.0000000001 in AdaGrad
    assert float("0.00000001") == 1e-8 and float("0.0000000001") == 1e-10
    assert 0.1 * 0 / (np.sqrt(0.0) + 1e-8) == 0
    step = 0.1 * 4.5 / (np.sqrt(20.25) + 1e-10)
    assert f"{step:.4f}" == "0.1000" and round(results["scratch"]["size_adagrad"][0], 4) == 0.1


def check(results: dict) -> None:
    math_section_numbers(results)
    scratch, library = results["scratch"], results["library"]
    for name in ("w_adagrad", "w_rmsprop"):
        ours, theirs = scratch[name], library[name].numpy()
        assert np.allclose(ours, theirs, atol=TOLERANCE), f"{name}: from scratch {ours} differs from PyTorch {theirs}"
