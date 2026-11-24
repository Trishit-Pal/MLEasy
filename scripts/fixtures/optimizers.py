"""Each optimizer on the 'valley' surface f = 0.5 x^2 + 10 y^2, in NumPy, checked against PyTorch."""
import numpy as np

START = np.array([-4.5, 1.5])
LR, MOMENTUM, DECAY, BETA1, BETA2 = 0.04, 0.9, 0.9, 0.9, 0.999
REPORT_AT = (1, 2, 50)
NAMES = ("gd", "momentum", "nesterov", "adagrad", "rmsprop", "adam")


def grad(p):
    return np.array([p[0], 20 * p[1]])


def run_numpy(name):
    p = START.copy()
    v = np.zeros(2)       # momentum memory
    g2 = np.zeros(2)      # memory of squared gradients
    m = np.zeros(2)       # Adam's average gradient
    out = {}
    for t in range(1, max(REPORT_AT) + 1):
        g = grad(p)
        if name == "gd":
            p = p - LR * g
        elif name == "momentum":
            v = MOMENTUM * v + g
            p = p - LR * v
        elif name == "nesterov":
            v = MOMENTUM * v + g
            p = p - LR * (g + MOMENTUM * v)
        elif name == "adagrad":
            g2 = g2 + g ** 2
            p = p - LR * g / (np.sqrt(g2) + 1e-10)
        elif name == "rmsprop":
            g2 = DECAY * g2 + (1 - DECAY) * g ** 2
            p = p - LR * g / (np.sqrt(g2) + 1e-8)
        elif name == "adam":
            m = BETA1 * m + (1 - BETA1) * g
            g2 = BETA2 * g2 + (1 - BETA2) * g ** 2
            m_hat = m / (1 - BETA1 ** t)
            g2_hat = g2 / (1 - BETA2 ** t)
            p = p - LR * m_hat / (np.sqrt(g2_hat) + 1e-8)
        if t in REPORT_AT:
            out[str(t)] = {"x": float(p[0]), "y": float(p[1])}
    return out


def run_torch(name):
    import torch

    p = torch.tensor(START, dtype=torch.float64, requires_grad=True)
    make = {
        "gd": lambda: torch.optim.SGD([p], lr=LR),
        "momentum": lambda: torch.optim.SGD([p], lr=LR, momentum=MOMENTUM),
        "nesterov": lambda: torch.optim.SGD([p], lr=LR, momentum=MOMENTUM, nesterov=True),
        "adagrad": lambda: torch.optim.Adagrad([p], lr=LR, eps=1e-10),
        "rmsprop": lambda: torch.optim.RMSprop([p], lr=LR, alpha=DECAY, eps=1e-8),
        "adam": lambda: torch.optim.Adam([p], lr=LR, betas=(BETA1, BETA2), eps=1e-8),
    }
    opt = make[name]()
    for _ in range(max(REPORT_AT)):
        opt.zero_grad()
        loss = 0.5 * p[0] ** 2 + 10 * p[1] ** 2
        loss.backward()
        opt.step()
    return p.detach().numpy()


def schedules(total, base):
    out = {}
    for step in (0, 10, 50, 99):
        out[str(step)] = {
            "constant": base,
            "step": base * 0.5 ** (step // (total // 4)),
            "exponential": base * 0.01 ** (step / total),
            "cosine": base * 0.5 * (1 + np.cos(np.pi * step / total)),
        }
    return out


def optimizers():
    runs = {}
    for name in NAMES:
        runs[name] = run_numpy(name)
        ours = np.array([runs[name]["50"]["x"], runs[name]["50"]["y"]])
        assert np.allclose(ours, run_torch(name), atol=1e-9), f"{name}: NumPy and PyTorch disagree"

    total, base = 100, 0.1
    return {
        "start": {"x": float(START[0]), "y": float(START[1])},
        "hyper": {"learningRate": LR, "momentum": MOMENTUM, "decay": DECAY, "beta1": BETA1, "beta2": BETA2},
        "runs": runs,
        "schedule": {"base": base, "totalSteps": total, "at": schedules(total, base)},
    }
