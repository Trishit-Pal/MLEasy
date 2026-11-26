"""The from-scratch momentum and Nesterov walks must end exactly where PyTorch's do."""
import numpy as np

TOLERANCE = 1e-9


def walk_on_w_squared(learning_rate, steps, beta=0.9):
    """Momentum on L = w^2 from w = 4: the rows (w now, slope, new speed, step, new w), unrounded."""
    w, speed, rows = 4.0, 0.0, []
    for _ in range(steps):
        g = 2 * w
        speed = beta * speed + g
        rows.append((w, g, speed, learning_rate * speed, w - learning_rate * speed))
        w = w - learning_rate * speed
    return rows


# numbers of the math section
def math_section_numbers(results: dict) -> None:
    def r(value, digits=10):
        return round(value, digits)

    # 1. the first step: 0.9 * 0 + 8 = 8, 0.02 * 8 = 0.16, 4 - 0.16 = 3.84
    assert 0.9 * 0 + 8 == 8 and r(0.02 * 8) == 0.16 and r(4 - 0.16) == 3.84
    # 2. the table with the learning rate 0.02, as it rounds the numbers
    table = [(4, 8, 8, 0.16, 3.84), (3.84, 7.68, 14.88, 0.30, 3.54), (3.54, 7.08, 20.48, 0.41, 3.13),
             (3.13, 6.27, 24.69, 0.49, 2.64)]
    rows = walk_on_w_squared(0.02, 4)
    for row, shown in zip(rows, table):
        assert tuple(round(value, 2) for value in row) == shown
    assert [r(0.9 * rows[i][2], 2) for i in range(3)] == [7.2, 13.39, 18.43]
    plain = [4.0]
    for _ in range(4):
        plain.append(plain[-1] - 0.02 * 2 * plain[-1])
    assert [round(plain[i] - plain[i + 1], 2) for i in range(4)] == [0.16, 0.15, 0.15, 0.14] and round(plain[4], 2) == 3.40
    # 3. the speed after three steps: 0.81 * 8 + 0.9 * 7.68 + 7.0848 = 6.48 + 6.912 + 7.0848 = 20.4768
    g1, g2, g3 = (row[1] for row in rows[:3])
    assert (r(g1), r(g2), r(g3)) == (8, 7.68, 7.0848) and r(rows[2][0]) == 3.5424 and r(0.9 ** 2) == 0.81
    assert r(0.81 * 8) == 6.48 and r(0.9 * 7.68) == 6.912 and r(6.48 + 6.912 + 7.0848) == 20.4768
    assert r(0.81 * g1 + 0.9 * g2 + g3) == r(rows[2][2]) == 20.4768 and round(20.4768, 2) == 20.48
    # 4. the top speed: g, 1.9 g, 2.71 g, ... comes closer to g / (1 - beta)
    assert r(1 + 0.9) == 1.9 and r(1 + 0.9 + 0.81) == 2.71 and r(1 / (1 - 0.9)) == 10 and r(1 / (1 - 0.99)) == 100
    speed = 0.0
    for _ in range(200):
        speed = 0.9 * speed + 1
    assert abs(speed - 10) < 1e-8 and r(0.9 * 10 + 1) == 10
    # 5. overshoot with the learning rate 0.1: (new w, loss) as the table rounds them
    rows = walk_on_w_squared(0.1, 5)
    assert [(round(row[4], 2), round(row[4] ** 2, 2)) for row in rows] == [
        (3.2, 10.24), (1.84, 3.39), (0.25, 0.06), (-1.23, 1.52), (-2.32, 5.39)]
    # 6. Nesterov's first step from w = 4: 0.02 * (8 + 0.9 * 8) = 0.02 * 15.2 = 0.304, and 4 - 0.304 = 3.696
    assert r(0.9 * 8) == 7.2 and r(8 + 7.2) == 15.2 and r(0.02 * 15.2) == 0.304 and r(4 - 0.304) == 3.696
    assert r(1 + 0.9) == 1.9 and r(0.304 / 0.16) == 1.9
    # the first row of scratch.out.txt: Nesterov 18.3929, momentum 24.3235
    _, losses_momentum = results["scratch"]["walk"]("momentum")
    _, losses_nesterov = results["scratch"]["walk"]("nesterov")
    assert round(losses_momentum[0], 4) == 24.3235 and round(losses_nesterov[0], 4) == 18.3929


def check(results: dict) -> None:
    math_section_numbers(results)
    scratch, library = results["scratch"], results["library"]
    for name in ("w_momentum", "w_nesterov"):
        ours, theirs = scratch[name], library[name].numpy()
        assert np.allclose(ours, theirs, atol=TOLERANCE), f"{name}: from scratch {ours} differs from PyTorch {theirs}"
