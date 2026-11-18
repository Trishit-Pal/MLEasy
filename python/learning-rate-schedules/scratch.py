import numpy as np

# ---- 1. Four schedules: each one says which learning rate to use at a given step ----
def constant(base, step, total):
    return base                                               # never changes

def step_decay(base, step, total):
    return base * 0.5 ** min(3, 4 * step // total)            # cut in half after each quarter of the run

def exponential(base, step, total):
    return base * 0.01 ** (step / total)                      # shrinks smoothly, down to 1% at the end

def cosine(base, step, total):
    return base * 0.5 * (1 + np.cos(np.pi * step / total))    # slow at first, then faster, then slow again

schedules = {"constant": constant, "step": step_decay, "exponential": exponential, "cosine": cosine}

# ---- 2. Gradient descent on the long narrow valley, with a schedule ----
def loss(w):
    return 0.5 * w[0] ** 2 + 10 * w[1] ** 2

def gradient(w):
    return np.array([w[0], 20 * w[1]])

base_rate = 0.1      # just too big for this valley when it never changes
total_steps = 100
final = {}

print("schedule      rate at step 0, 25, 50, 75, 99          loss after 100 steps")
for name, schedule in schedules.items():
    w = np.array([-4.5, 1.5])
    for step in range(total_steps):
        learning_rate = schedule(base_rate, step, total_steps)    # ask the schedule for this step's rate
        w = w - learning_rate * gradient(w)                       # then one normal step of gradient descent
    final[name] = w
    rates = "  ".join(f"{schedule(base_rate, s, total_steps):.4f}" for s in (0, 25, 50, 75, 99))
    print(f"{name:12s}  {rates}   {loss(w):10.4f}")
