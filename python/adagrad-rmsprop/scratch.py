import numpy as np

# ---- 1. The surface: the long narrow valley ----
def loss(w):
    return 0.5 * w[0] ** 2 + 10 * w[1] ** 2

def gradient(w):
    return np.array([w[0], 20 * w[1]])

# ---- 2. The settings ----
learning_rate = 0.1
decay = 0.9              # RMSProp only: how much of the old average is kept
steps = 100
start = np.array([-4.5, 1.5])

def walk(method):
    w = start.copy()
    memory = np.zeros(2)                 # one number for each parameter: how big its gradients have been
    losses, step_sizes = [], []
    for step in range(steps):
        g = gradient(w)
        if method == "adagrad":
            memory = memory + g ** 2                             # add up ALL squared gradients, for ever
            move = learning_rate * g / (np.sqrt(memory) + 1e-10)
        elif method == "rmsprop":
            memory = decay * memory + (1 - decay) * g ** 2       # an average that slowly forgets old gradients
            move = learning_rate * g / (np.sqrt(memory) + 1e-8)
        w = w - move                                             # each parameter moves by its own amount
        losses.append(loss(w))
        step_sizes.append(abs(move[0]))                          # remember how far w1 moved
    return w, losses, step_sizes

# ---- 3. Compare the two methods ----
w_adagrad, loss_adagrad, size_adagrad = walk("adagrad")
w_rmsprop, loss_rmsprop, size_rmsprop = walk("rmsprop")

print("step   AdaGrad loss   AdaGrad step for w1   RMSProp loss   RMSProp step for w1")
for step in (1, 2, 10, 50, 100):
    i = step - 1
    print(f"{step:4d}   {loss_adagrad[i]:12.4f}   {size_adagrad[i]:19.4f}   {loss_rmsprop[i]:12.4f}   {size_rmsprop[i]:19.4f}")
