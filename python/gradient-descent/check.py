"""The from-scratch gradient descent and PyTorch's must end at the same place."""
from pathlib import Path

import numpy as np

TOLERANCE = 1e-9


def scratch_start_w2() -> float:
    """The start of w2 as scratch.py prints it in its first line (the playground's valley starts there too)."""
    first_line = (Path(__file__).with_name("scratch.out.txt")).read_text(encoding="utf-8").splitlines()[0]
    return float(first_line.split("w2 =")[1].split()[0])


def gradient_w2(results: dict, w2: float) -> float:
    """The slope of the valley in the steep direction, from scratch.py's gradient function."""
    return float(results["scratch"]["gradient"](np.array([0.0, w2]))[1])


# numbers of the math section
def math_section_numbers(results: dict) -> None:
    def r(value, digits=10):
        return round(value, digits)

    # 1. L = w^2 from w = 4 with the learning rate 0.25: (w now, slope, step, new w, new loss)
    rows = [(4, 8, 2, 2, 4), (2, 4, 1, 1, 1), (1, 2, 0.5, 0.5, 0.25), (0.5, 1, 0.25, 0.25, 0.0625)]
    w = 4
    for now, slope, step, new, new_loss in rows:
        assert w == now and 2 * w == slope and 0.25 * slope == step and w - step == new and new ** 2 == new_loss
        w = new
    assert 4 ** 2 == 16
    # 2. one step from w = -2: the slope -4, and -2 - 0.25 * (-4) = -2 + 1 = -1
    assert 2 * -2 == -4 and 0.25 * -4 == -1 and -2 - 0.25 * -4 == -2 + 1 == -1
    # 3. the round bowl from (-4, 3) with the learning rate 0.1
    assert (-4) ** 2 + 3 ** 2 == 16 + 9 == 25 and (2 * -4, 2 * 3) == (-8, 6)
    assert r(-4 - 0.1 * -8) == -3.2 and r(3 - 0.1 * 6) == 2.4
    assert r((-3.2) ** 2) == 10.24 and r(2.4 ** 2) == 5.76 and r(10.24 + 5.76) == 16
    # 4. the learning rate 1.1 from w = 4: (w now, slope, step, new w, new loss) as the table rounds them
    rows = [(4, 8, 8.8, -4.8, 23.04), (-4.8, -9.6, -10.56, 5.76, 33.18), (5.76, 11.52, 12.67, -6.91, 47.78)]
    w = 4
    for now, slope, step, new, new_loss in rows:
        assert r(w, 2) == now and r(2 * w, 2) == slope and r(1.1 * 2 * w, 2) == step
        w = w - 1.1 * 2 * w
        assert r(w, 2) == new and r(w ** 2, 2) == new_loss
    assert [round(x) for x in (16, 23.04, 33.18, 47.78)] == [16, 23, 33, 48]
    # 5. one step on L = w^2 is w times (1 - 2 * learning rate)
    for lr in (0.04, 0.25, 0.5, 0.75, 1.1):
        for w in (-4.8, -2, 4):
            assert r(w - lr * 2 * w) == r((1 - 2 * lr) * w)
    assert 1 - 2 * 0.25 == 0.5 and 4 * 0.5 == 2 and 2 * 0.5 == 1
    assert r(1 - 2 * 1.1) == -1.2 and r(2 * 1.1) == 2.2 and r(4 * -1.2) == -4.8 and r(-4.8 * -1.2) == 5.76
    # the ranges of step 5, by really walking: the distance to 0 shrinks, stays or grows at every step
    def distances(slope_factor, lr, start, steps=40):
        w, seen, signs = start, [abs(start)], []
        for _ in range(steps):
            w = w - lr * slope_factor * w           # the rule of step 2 with the slope slope_factor * w
            seen.append(abs(w))
            signs.append(w > 0)
        return seen, signs

    def shrinks(seen):
        return all(b < a for a, b in zip(seen, seen[1:]))

    def stays(seen):
        return all(abs(b - seen[0]) < 1e-9 for b in seen)

    def grows(seen):
        return all(b > a for a, b in zip(seen, seen[1:]))

    for lr in (0.01, 0.25, 0.49, 0.51, 0.75, 0.99):     # alpha between 0 and 1 on L = w^2: closer to 0
        assert shrinks(distances(2, lr, 4.0)[0])
    for lr in (0.01, 0.25, 0.49):                       # below 0.5: w stays on its side
        assert all(distances(2, lr, 4.0)[1])
    for lr in (0.51, 0.75, 0.99):                       # between 0.5 and 1: w jumps over the bottom every step
        signs = distances(2, lr, 4.0)[1]
        assert all(a != b for a, b in zip(signs, signs[1:]))
    assert distances(2, 0.5, 4.0)[0][1] == 0            # exactly 0.5: one step lands on the bottom
    assert stays(distances(2, 1.0, 4.0)[0])             # exactly 1: the distance stays 4
    for lr in (1.01, 1.1, 1.5):                         # above 1: every jump lands higher
        assert grows(distances(2, lr, 4.0)[0])
    # the steep direction of the valley (slope 20 w2, start w2 = 1.5): the limit is 0.1
    assert scratch_start_w2() == 1.5
    for lr in (0.04, 0.09, 0.099):
        assert shrinks(distances(20, lr, 1.5)[0])
    assert stays(distances(20, 0.1, 1.5)[0]) and r(1 - 20 * 0.1) == -1 and r(1 - 2) == -1
    w2 = 1.5
    for expected in (-1.5, 1.5, -1.5, 1.5):
        w2 = w2 - 0.1 * gradient_w2(results, w2)
        assert r(w2) == expected
    for lr in (0.101, 0.11):
        assert grows(distances(20, lr, 1.5)[0])
    # the valley of the playground and of scratch.py: the steep direction has the slope 20 w2
    gradient = results["scratch"]["gradient"]
    assert gradient(np.array([0.0, 1.0]))[1] == 20 and gradient(np.array([1.0, 0.0]))[0] == 1
    assert r(1 - 20 * 0.11) == -1.2 and r(20 * 0.11) == 2.2 and r(1 - 20 * 0.09) == -0.8 and r(20 * 0.09) == 1.8
    assert r(1 - 20 * 0.04) == 0.2 and r(20 * 0.04) == 0.8 and r(1.5 * 0.2) == 0.3 and r(0.3 * 0.2) == 0.06
    w = np.array([-4.5, 1.5])
    for printed in (0.3, 0.06):                 # scratch.py prints w2 = 0.3000 and 0.0600 after steps 1 and 2
        w = w - 0.04 * gradient(w)
        assert r(w[1], 4) == printed


def check(results: dict) -> None:
    math_section_numbers(results)
    ours = results["scratch"]["w"]
    theirs = results["library"]["w"].detach().numpy()
    assert np.allclose(ours, theirs, atol=TOLERANCE), f"from scratch {ours} differs from PyTorch {theirs}"
