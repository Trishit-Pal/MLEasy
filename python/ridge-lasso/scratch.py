import numpy as np

# ---- 1. The data: 40 points that follow a wave, plus random noise. 15 for training, 25 for testing. ----
rng = np.random.default_rng(1)
x = rng.uniform(0, 5, size=40)
y = 20 + 15 * np.sin(1.3 * x) + rng.normal(0, 4, size=40)
x_train, y_train, x_test, y_test = x[:15], y[:15], x[15:], y[15:]

# ---- 2. The columns of a degree 9 curve: x, x^2, ..., x^9, each scaled to mean 0 and spread 1 ----
low, high = x_train.min(), x_train.max()

def make_table(inputs):
    t = 2 * (inputs - low) / (high - low) - 1                # squeeze x into -1..1, so that the powers stay small
    return np.column_stack([t ** power for power in range(1, 10)])

column_mean = make_table(x_train).mean(axis=0)
column_spread = make_table(x_train).std(axis=0)

def scaled_table(inputs):
    return (make_table(inputs) - column_mean) / column_spread

Z = scaled_table(x_train)
intercept = y_train.mean()                                   # the intercept is not penalised
target = y_train - intercept
n = len(y_train)

# ---- 3. Ridge: one exact formula ----
def fit_ridge(alpha):
    # (Z^T Z + alpha * I) w = Z^T y.  Without "alpha * I" this is plain least squares.
    return np.linalg.solve(Z.T @ Z + alpha * np.eye(9), Z.T @ target)

# ---- 4. Lasso: improve one weight at a time, again and again ----
def soft_threshold(value, amount):
    """Pull a number towards 0 by `amount`, and stop at 0."""
    if value > amount:
        return value - amount
    if value < -amount:
        return value + amount
    return 0.0

def fit_lasso(alpha, sweeps=20000):
    w = np.zeros(9)
    for _ in range(sweeps):
        biggest_move = 0.0
        for j in range(9):
            left_over = target - Z @ w + Z[:, j] * w[j]      # what the other eight columns do not explain
            pull = Z[:, j] @ left_over / n                   # how well column j explains it
            new_weight = soft_threshold(pull, alpha)         # this line can give exactly 0
            biggest_move = max(biggest_move, abs(new_weight - w[j]))
            w[j] = new_weight
        if biggest_move < 1e-10:                             # nothing moves any more: finished
            break
    return w

# ---- 5. Compare ----
def loss(w, inputs, answers):
    return np.mean((scaled_table(inputs) @ w + intercept - answers) ** 2)

models = {
    "no penalty": fit_ridge(1e-10),
    "ridge, alpha 0.01": fit_ridge(0.01),
    "ridge, alpha 100": fit_ridge(100),
    "lasso, alpha 0.1": fit_lasso(0.1),
    "lasso, alpha 1": fit_lasso(1.0),
}
print("model                training loss   test loss   size of weights   weights that are 0")
for name, w in models.items():
    size = np.sqrt(np.sum(w ** 2))
    print(f"{name:18s} {loss(w, x_train, y_train):15.2f} {loss(w, x_test, y_test):11.2f} {size:17.2f} {np.sum(w == 0):20d}")

print("\nweights of ridge, alpha 0.01:", " ".join(f"{v:7.2f}" for v in models["ridge, alpha 0.01"]))
print("weights of lasso, alpha 1   :", " ".join(f"{v:7.2f}" for v in models["lasso, alpha 1"]))
