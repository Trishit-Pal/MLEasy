import numpy as np

# ---- 1. The surface: the same long narrow valley as in the gradient descent lesson ----
def loss(w):
    return 0.5 * w[0] ** 2 + 10 * w[1] ** 2

def gradient(w):
    return np.array([w[0], 20 * w[1]])

# ---- 2. The settings ----
learning_rate = 0.01     # a small learning rate: plain gradient descent is slow with it
momentum = 0.9           # how much of the old speed is kept at every step
steps = 100
start = np.array([-4.5, 1.5])

def walk(method):
    w = start.copy()
    speed = np.zeros(2)                             # the ball stands still at the start
    losses = []
    for step in range(steps):
        g = gradient(w)                             # the slope where we are now
        if method == "plain":
            w = w - learning_rate * g               # gradient descent: use only this slope
        elif method == "momentum":
            speed = momentum * speed + g            # keep 90% of the old speed, add the new slope
            w = w - learning_rate * speed           # move with the speed
        elif method == "nesterov":
            speed = momentum * speed + g            # the same speed as for momentum
            w = w - learning_rate * (g + momentum * speed)   # but give the newest slope an extra say
        losses.append(loss(w))
    return w, losses

# ---- 3. Compare the three methods ----
print("step     plain    momentum   nesterov")
results = {method: walk(method) for method in ("plain", "momentum", "nesterov")}
for step in (1, 5, 10, 25, 50, 100):
    row = "   ".join(f"{results[m][1][step - 1]:8.4f}" for m in ("plain", "momentum", "nesterov"))
    print(f"{step:4d}  {row}")

w_momentum = results["momentum"][0]
w_nesterov = results["nesterov"][0]
