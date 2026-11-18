import numpy as np

# ---- 1. The data: 40 points that follow a wave, plus some random noise ----
rng = np.random.default_rng(1)
x = rng.uniform(0, 5, size=40)
y = 20 + 15 * np.sin(1.3 * x) + rng.normal(0, 4, size=40)

x_train, y_train = x[:20], y[:20]    # the first 20 points: the model learns from these
x_test, y_test = x[20:], y[20:]      # the last 20 points: the model never sees these while learning

def mean_squared_error(prediction, answer):
    return np.mean((prediction - answer) ** 2)

# ---- 2. Fit curves of three different degrees ----
print("degree   training loss   test loss")
losses = {}
for degree in (1, 3, 9):
    # One column for each power of x: x^degree, ..., x^2, x, 1
    table_train = np.vander(x_train, degree + 1)
    table_test = np.vander(x_test, degree + 1)

    # Least squares: the coefficients that make the curve closest to the training points
    coefficients, *_ = np.linalg.lstsq(table_train, y_train, rcond=None)

    train_loss = mean_squared_error(table_train @ coefficients, y_train)
    test_loss = mean_squared_error(table_test @ coefficients, y_test)
    losses[degree] = (train_loss, test_loss)
    print(f"{degree:4d}   {train_loss:13.2f}   {test_loss:9.2f}")
