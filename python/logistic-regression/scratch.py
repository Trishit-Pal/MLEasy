import numpy as np

# ---- 1. The data: hours studied by 24 students, and whether each one passed (1) or failed (0) ----
rng = np.random.default_rng(7)
hours = np.round(rng.uniform(0.5, 9.5, size=24), 1)
chance = 1 / (1 + np.exp(-1.2 * (hours - 5)))            # the more hours, the higher the chance to pass
passed = (rng.uniform(size=24) < chance).astype(int)

# Scale the input to mean 0 and spread 1. Gradient descent works much better on scaled inputs.
mean, spread = hours.mean(), hours.std()
x = (hours - mean) / spread


def sigmoid(z):
    """Squeezes any number into the range 0 to 1."""
    return 1 / (1 + np.exp(-z))


def log_loss(p):
    # for a student who passed, the cost is -ln(p). For one who failed, it is -ln(1 - p).
    return -np.mean(passed * np.log(p) + (1 - passed) * np.log(1 - p))


# ---- 2. Gradient descent ----
w, b = 0.0, 0.0                                          # start: every student gets a chance of 0.5
learning_rate = 1.0
print(" step      w       b     loss")
for step in range(5001):
    p = sigmoid(w * x + b)                               # the score w*x + b, turned into a chance for every student
    if step in (0, 1, 10, 100, 1000, 5000):
        print(f"{step:5d}  {w:6.3f}  {b:6.3f}  {log_loss(p):.4f}")
    error = p - passed                                   # predicted chance minus the right answer (0 or 1)
    w -= learning_rate * np.mean(error * x)              # the same two lines as in linear regression
    b -= learning_rate * np.mean(error)

# ---- 3. The same model, written for hours instead of the scaled input ----
w_hours = w / spread
b_hours = b - w * mean / spread
print(f"\nFor hours:  w = {w_hours:.3f}   b = {b_hours:.3f}")


def predict_chance(new_hours):
    return sigmoid(w_hours * new_hours + b_hours)


# ---- 4. Use the model ----
middle = -b_hours / w_hours                              # where the score is 0, so the chance is exactly 0.5
print(f"The chance is 0.5 at {middle:.2f} hours.")
for new_hours in (2, 4, 6):
    answer = "pass" if predict_chance(new_hours) >= 0.5 else "fail"
    print(f"{new_hours} hours:  chance to pass = {predict_chance(new_hours):.3f}  ->  {answer}")

guesses = (predict_chance(hours) >= 0.5).astype(int)
accuracy = np.mean(guesses == passed)
print(f"\nRight for {np.sum(guesses == passed)} of {len(passed)} students (accuracy {accuracy:.3f})")
