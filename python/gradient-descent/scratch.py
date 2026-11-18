import numpy as np

# ---- 1. The surface we want to walk down: a long narrow valley ----
def loss(w):                                    # the height at the point w = [w1, w2]
    return 0.5 * w[0] ** 2 + 10 * w[1] ** 2

def gradient(w):                                # the slope in each direction (it points uphill)
    return np.array([w[0], 20 * w[1]])

# ---- 2. The start, and the settings ----
w = np.array([-4.5, 1.5])    # where we start: w1 = -4.5, w2 = 1.5
learning_rate = 0.04         # how big each step is
steps = 100                  # how many steps to take

print(f"step   0   w1 = {w[0]:7.4f}   w2 = {w[1]:7.4f}   loss = {loss(w):8.4f}")

# ---- 3. Gradient descent: step against the gradient, again and again ----
for step in range(1, steps + 1):
    w = w - learning_rate * gradient(w)         # the whole method is this one line

    if step in (1, 2, 10, 50, 100):             # print a few steps so we can watch the loss fall
        print(f"step {step:3d}   w1 = {w[0]:7.4f}   w2 = {w[1]:7.4f}   loss = {loss(w):8.4f}")
