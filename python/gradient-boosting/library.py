import numpy as np
from sklearn.ensemble import GradientBoostingRegressor

# ---- 1. The same data and the same split as before ----
rng = np.random.default_rng(1)
x = rng.uniform(0, 5, size=40)
y = 20 + 15 * np.sin(1.3 * x) + rng.normal(0, 4, size=40)

is_test = np.arange(40) % 4 == 3
x_train, y_train = x[~is_test].reshape(-1, 1), y[~is_test]
x_test, y_test = x[is_test].reshape(-1, 1), y[is_test]

# ---- 2. Gradient boosting: 100 trees of depth 2, each added with a share of 0.1 ----
model = GradientBoostingRegressor(n_estimators=100, learning_rate=0.1, max_depth=2, random_state=0)
model.fit(x_train, y_train)

test_losses = [np.mean((y_test - guess) ** 2) for guess in model.staged_predict(x_test)]   # after 1, 2, 3, ... trees
best = int(np.argmin(test_losses)) + 1
print(f"training loss with 100 trees: {np.mean((y_train - model.predict(x_train)) ** 2):.2f}")
print(f"test loss with 100 trees    : {test_losses[-1]:.2f}")
print(f"best number of trees        : {best}  (test loss {test_losses[best - 1]:.2f})")

# ---- 3. The learning rate against the number of trees ----
print("\nlearning rate   best number of trees   test loss there   test loss with 100 trees")
for rate in (0.01, 0.05, 0.1, 0.3, 1.0):
    other = GradientBoostingRegressor(n_estimators=100, learning_rate=rate, max_depth=2, random_state=0).fit(x_train, y_train)
    losses = [np.mean((y_test - guess) ** 2) for guess in other.staged_predict(x_test)]
    best_here = int(np.argmin(losses)) + 1
    print(f"{rate:13.2f}   {best_here:20d}   {losses[best_here - 1]:15.2f}   {losses[-1]:24.2f}")

# ---- 4. Early stopping: stop by itself when a part of the data that is kept aside stops getting better ----
careful = GradientBoostingRegressor(
    n_estimators=500, learning_rate=0.1, max_depth=2,
    validation_fraction=0.25, n_iter_no_change=10, random_state=0,   # keep a quarter aside; stop after 10 rounds without gain
)
careful.fit(x_train, y_train)
print(f"\nwith early stopping: asked for 500 trees, stopped after {careful.n_estimators_}")
print(f"test loss of that model: {np.mean((y_test - careful.predict(x_test)) ** 2):.2f}")
