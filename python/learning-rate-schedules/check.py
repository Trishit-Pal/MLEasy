"""Gradient descent with each from-scratch schedule must end where PyTorch's schedulers end."""
import numpy as np

TOLERANCE = 1e-6


def warm_up_rates(base, warm_up_steps):
    """PyTorch's LinearLR from 1/W to 1 over W - 1 steps: the rates of the first W steps."""
    import torch
    w = torch.zeros(1, requires_grad=True)
    optimizer = torch.optim.SGD([w], lr=base)
    scheduler = torch.optim.lr_scheduler.LinearLR(optimizer, start_factor=1 / warm_up_steps, end_factor=1.0,
                                                  total_iters=warm_up_steps - 1)
    rates = []
    for _ in range(warm_up_steps):
        rates.append(optimizer.param_groups[0]["lr"])
        optimizer.step()
        scheduler.step()
    return rates


# numbers of the math section
def math_section_numbers(results: dict) -> None:
    def r(value, digits=10):
        return round(value, digits)

    scratch = results["scratch"]
    constant, step_decay = scratch["constant"], scratch["step_decay"]
    exponential, cosine = scratch["exponential"], scratch["cosine"]
    # 1. constant: 0.1 at every step
    assert all(constant(0.1, t, 100) == 0.1 for t in range(100))
    # 2. step decay: the table, and step 60: 4 * 60 / 100 = 2.4, so k = 2, and 0.1 * 0.5^2 = 0.1 * 0.25 = 0.025
    for first, last, k, rate in ((0, 24, 0, 0.1), (25, 49, 1, 0.05), (50, 74, 2, 0.025), (75, 99, 3, 0.0125)):
        assert all(r(step_decay(0.1, t, 100)) == rate == r(0.1 * 0.5 ** k) for t in range(first, last + 1))
    assert r(0.1 * 0.5) == 0.05 and r(0.05 * 0.5) == 0.025 and r(0.025 * 0.5) == 0.0125
    assert r(4 * 60 / 100) == 2.4 and 4 * 60 // 100 == 2 and 0.5 ** 2 == 0.25 and r(0.1 * 0.25) == 0.025
    assert r(step_decay(0.1, 60, 100)) == 0.025
    # 3. exponential: q = 0.01^(1/T) is about 0.955, the gamma of library.py; q^t = 0.01^(t/T)
    q = 0.01 ** (1 / 100)
    assert round(q, 3) == 0.955 and all(r(q ** t) == r(0.01 ** (t / 100)) for t in range(101))
    assert r(0.01 ** 0.5) == 0.1 and r(0.1 * 0.1) == 0.01 and r(exponential(0.1, 50, 100)) == 0.01
    assert r(0.1 * 0.01) == 0.001 and round(exponential(0.1, 99, 100), 4) == 0.001
    assert round(exponential(0.1, 25, 100), 3) == 0.032
    # 4. cosine: the three points, and step 25 from the code: 0.1 * 1/2 * (1 + 0.7071) = 0.0854
    assert [r(cosine(0.1, t, 100)) for t in (0, 50, 100)] == [0.1, 0.05, 0]
    assert round(np.cos(np.pi / 4), 4) == 0.7071 and round(0.1 * 0.5 * (1 + 0.7071), 4) == 0.0854
    assert round(cosine(0.1, 25, 100), 4) == 0.0854
    # 5. warm-up with W = 5: 0.1 * (t + 1) / 5 is 0.02, 0.04, 0.06, 0.08, 0.1, the same as PyTorch's LinearLR
    ours = [r(0.1 * (t + 1) / 5) for t in range(5)]
    assert ours == [0.02, 0.04, 0.06, 0.08, 0.1] == [r(x) for x in warm_up_rates(0.1, 5)]
    assert r(0.1 * 1 / 5) == 0.02 and r(0.1 * 3 / 5) == 0.06 and r(0.1 * 5 / 5) == 0.1
    # 6. the steep direction of the valley: w2 times (1 - 20 * rate)
    assert r(1 - 20 * 0.1) == -1 and r(1 - 20 * 0.05) == 0 and r(1 - 20 * 0.025) == 0.5
    w2 = 1.5
    for expected in (-1.5, 1.5, -1.5):
        w2 = (1 - 20 * 0.1) * w2
        assert r(w2) == expected


def check(results: dict) -> None:
    math_section_numbers(results)
    ours = results["scratch"]["final"]
    theirs = results["library"]["final"]
    for name in ("step", "exponential", "cosine"):
        a, b = ours[name], theirs[name][0].numpy()
        assert np.allclose(a, b, atol=TOLERANCE), f"{name}: from scratch {a} differs from PyTorch {b}"
