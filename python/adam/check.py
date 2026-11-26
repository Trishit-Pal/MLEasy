"""The from-scratch Adam walk must end exactly where PyTorch's does."""
import numpy as np

TOLERANCE = 1e-9


# numbers of the math section
def math_section_numbers(results: dict) -> None:
    def r(value, digits=10):
        return round(value, digits)

    # 1. the memories after the first step of scratch.py
    g = results["scratch"]["gradient"](np.array([-4.5, 1.5]))
    assert list(g) == [-4.5, 30] and list(g ** 2) == [20.25, 900]
    m, v = 0.1 * g, 0.001 * g ** 2
    assert [r(x) for x in m] == [-0.45, 3] and [r(x) for x in v] == [0.02025, 0.9]
    # 2. the table for a gradient that is always 4: m and v in the first three steps
    m, v, rows = 0.0, 0.0, []
    for _ in range(3):
        m, v = 0.9 * m + 0.1 * 4, 0.999 * v + 0.001 * 16
        rows.append((r(m, 3), r(v, 3)))
    assert rows == [(0.4, 0.016), (0.76, 0.032), (1.084, 0.048)] and r(0.9 * 0.4 + 0.4) == 0.76
    # 3. why dividing by 1 - beta^t gives back the gradient: (1 - b)(1 + b) = 1 - b^2, and one more step
    for b in (0.9, 0.999):
        assert r((1 - b) * (1 + b)) == r(1 - b ** 2)
        for t in range(1, 30):
            assert r(b * (1 - b ** t) + (1 - b)) == r(1 - b ** (t + 1))
    assert r(0.4 / (1 - 0.9)) == 4 and r(0.4 / 0.1) == 4 and r(0.016 / (1 - 0.999)) == 16 and r(0.016 / 0.001) == 16
    assert r(0.9 ** 2) == 0.81 and r(0.76 / (1 - 0.81)) == 4
    # how long the repair matters: 1 - 0.9^50 and 1 - 0.999^100
    assert round(1 - 0.9 ** 50, 3) == 0.995 and round(1 - 0.999 ** 100, 3) == 0.095
    # 4. the step with the gradient 4, and the first step of scratch.py: exactly 0.1 for each parameter
    assert r(0.1 * 4 / np.sqrt(16)) == r(0.1 * 4 / 4) == 0.1
    m_hat, v_hat = (0.1 * g) / (1 - 0.9), (0.001 * g ** 2) / (1 - 0.999)
    w = np.array([-4.5, 1.5]) - 0.1 * m_hat / (np.sqrt(v_hat) + 1e-8)
    assert [f"{x:.4f}" for x in w] == ["-4.4000", "1.4000"]   # as the first line of scratch.out.txt


def check(results: dict) -> None:
    math_section_numbers(results)
    ours = results["scratch"]["w"]
    theirs = results["library"]["w"].detach().numpy()
    assert np.allclose(ours, theirs, atol=TOLERANCE), f"from scratch {ours} differs from PyTorch {theirs}"
