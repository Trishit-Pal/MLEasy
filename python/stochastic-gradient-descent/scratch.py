import numpy as np

# ---- 1. The data: hours studied and exam score for 30 students ----
rng = np.random.default_rng(0)
hours = rng.uniform(0.5, 5, size=30)
score = 10 + 8 * hours + rng.normal(0, 4, size=30)

x = (hours - hours.mean()) / hours.std()    # scale the input, so one learning rate suits w and b
n = len(x)

# ---- 2. The settings ----
learning_rate = 0.05
batch_size = 5         # how many students we look at before each update
epochs = 40            # one epoch = one pass over all 30 students

w, b = 0.0, 0.0
shuffle = np.random.default_rng(1)   # a second random source, only for shuffling

def loss_on_all(w, b):
    return np.mean((w * x + b - score) ** 2)

print(f"epoch  0   loss = {loss_on_all(w, b):9.3f}")

# ---- 3. Mini-batch gradient descent ----
for epoch in range(1, epochs + 1):
    order = shuffle.permutation(n)                     # a new random order of the students for every epoch

    for start in range(0, n, batch_size):              # walk through that order, 5 students at a time
        batch = order[start:start + batch_size]        # the numbers of the students in this batch
        xb, yb = x[batch], score[batch]

        error = w * xb + b - yb                        # errors of the line, on these 5 students only
        dw = (2 / len(batch)) * np.sum(error * xb)     # the same gradient formulas as before,
        db = (2 / len(batch)) * np.sum(error)          # but worked out from 5 students instead of 30

        w = w - learning_rate * dw                     # one update
        b = b - learning_rate * db

    if epoch in (1, 2, 5, 10, 20, 40):
        print(f"epoch {epoch:2d}   loss = {loss_on_all(w, b):9.3f}   w = {w:6.3f}   b = {b:6.3f}")

updates = epochs * (n // batch_size)
print(f"{updates} updates in total, and each one looked at only {batch_size} students")
