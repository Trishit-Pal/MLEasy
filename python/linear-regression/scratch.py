import numpy as np

# ---- 1. The data: hours studied and exam score for 30 students ----
rng = np.random.default_rng(0)                       # gives the same "random" numbers every time
hours = rng.uniform(0.5, 5, size=30)                 # x: each student studied between 0.5 and 5 hours
score = 10 + 8 * hours + rng.normal(0, 4, size=30)   # y: about 10 + 8 points per hour, plus some luck

# ---- 2. Start with a bad line, and choose the settings ----
w = 0.0                # slope: we start at 0
b = 0.0                # intercept: we start at 0
learning_rate = 0.05   # how big each step is
steps = 2000           # how many steps to take
n = len(hours)         # number of students (30)

loss = np.mean((w * hours + b - score) ** 2)         # how wrong the starting line is
print(f"step    0   loss = {loss:8.3f}   w = {w:6.3f}   b = {b:6.3f}")

# ---- 3. Gradient descent: take many small steps downhill ----
for step in range(1, steps + 1):
    prediction = w * hours + b              # the line's guess for every student
    error = prediction - score              # how far each guess is from the real score

    dw = (2 / n) * np.sum(error * hours)    # gradient for w: how the loss changes if w grows
    db = (2 / n) * np.sum(error)            # gradient for b: how the loss changes if b grows

    w = w - learning_rate * dw              # move w a small step downhill
    b = b - learning_rate * db              # move b a small step downhill

    if step in (1, 10, 100, 1000, 2000):    # print a few steps so we can watch the loss fall
        loss = np.mean((w * hours + b - score) ** 2)
        print(f"step {step:4d}   loss = {loss:8.3f}   w = {w:6.3f}   b = {b:6.3f}")

# ---- 4. Use the line to predict ----
print(f"The line: score = {w:.3f} * hours + {b:.3f}")
print(f"Predicted score for 3 hours of study: {w * 3 + b:.3f}")
