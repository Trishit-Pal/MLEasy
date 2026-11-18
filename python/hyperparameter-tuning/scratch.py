import numpy as np

# ---- 1. The data, cut into three groups ----
rng = np.random.default_rng(1)
x = rng.uniform(0, 5, size=40)
y = 20 + 15 * np.sin(1.3 * x) + rng.normal(0, 4, size=40)

x_train, y_train = x[:20], y[:20]        # the model learns from these
x_val, y_val = x[20:30], y[20:30]        # used to choose the settings ("validation")
x_test, y_test = x[30:], y[30:]          # used once, at the very end

# ---- 2. The model: a curve with two settings (degree and ridge strength) ----
low, high = x_train.min(), x_train.max()

def powers(values, degree):
    t = 2 * (values - low) / (high - low) - 1                     # squeeze x into -1..1
    return np.column_stack([t ** p for p in range(degree + 1)])   # columns: 1, t, t^2, ..., t^degree

def train(degree, ridge):
    table = powers(x_train, degree)
    penalty = np.sqrt(ridge) * np.eye(degree + 1)[1:]             # extra rows that pull the weights towards 0
    weights, *_ = np.linalg.lstsq(np.vstack([table, penalty]), np.concatenate([y_train, np.zeros(degree)]), rcond=None)
    return weights

def loss(weights, values, answers):
    return np.mean((powers(values, len(weights) - 1) @ weights - answers) ** 2)

# ---- 3. Grid search: try every combination of a few chosen values ----
degrees = [1, 3, 5, 7, 9, 12]
ridges = [0.0001, 0.01, 1, 100]

best_grid = None
print("validation loss        ridge = " + "".join(f"{r:>10}" for r in ridges))
for degree in degrees:
    row = []
    for ridge in ridges:
        validation_loss = loss(train(degree, ridge), x_val, y_val)   # train, then judge on the validation points
        row.append(validation_loss)
        if best_grid is None or validation_loss < best_grid[0]:
            best_grid = (validation_loss, degree, ridge)
    print(f"degree {degree:2d}                   " + "".join(f"{v:10.2f}" for v in row))

print(f"grid search, 24 tries:   best validation loss {best_grid[0]:.2f} with degree {best_grid[1]} and ridge {best_grid[2]}")

# ---- 4. Random search: the same number of tries, at random places ----
pick = np.random.default_rng(7)
best_random = None
for _ in range(24):
    degree = int(pick.integers(1, 13))            # a whole number from 1 to 12
    ridge = 10 ** pick.uniform(-4, 3)             # between 0.0001 and 1000, spread evenly over the powers of 10
    validation_loss = loss(train(degree, ridge), x_val, y_val)
    if best_random is None or validation_loss < best_random[0]:
        best_random = (validation_loss, degree, ridge)

print(f"random search, 24 tries: best validation loss {best_random[0]:.2f} with degree {best_random[1]} and ridge {best_random[2]:.4f}")

# ---- 5. The honest final number: the chosen model on the test points ----
test_loss = loss(train(best_grid[1], best_grid[2]), x_test, y_test)
print(f"test loss of the model chosen by grid search: {test_loss:.2f}")
