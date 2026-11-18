import numpy as np

# ---- 1. The surface: the long narrow valley ----
def loss(w):
    return 0.5 * w[0] ** 2 + 10 * w[1] ** 2

def gradient(w):
    return np.array([w[0], 20 * w[1]])

# ---- 2. The settings (these are the usual ones, except the learning rate) ----
learning_rate = 0.1
beta1 = 0.9        # memory for the direction (like momentum)
beta2 = 0.999      # memory for the size (like RMSProp)
steps = 100

w = np.array([-4.5, 1.5])    # where we start
m = np.zeros(2)              # running average of the gradients: the direction
v = np.zeros(2)              # running average of the squared gradients: the size

# ---- 3. Adam ----
for t in range(1, steps + 1):
    g = gradient(w)

    m = beta1 * m + (1 - beta1) * g           # idea 1, from momentum: remember the direction
    v = beta2 * v + (1 - beta2) * g ** 2      # idea 2, from RMSProp: remember the size

    m_fixed = m / (1 - beta1 ** t)            # both averages start at 0, so early on they are too small.
    v_fixed = v / (1 - beta2 ** t)            # dividing by these numbers repairs that ("bias correction")

    w = w - learning_rate * m_fixed / (np.sqrt(v_fixed) + 1e-8)   # direction divided by size

    if t in (1, 2, 10, 50, 100):
        print(f"step {t:3d}   w1 = {w[0]:7.4f}   w2 = {w[1]:7.4f}   loss = {loss(w):8.4f}")
