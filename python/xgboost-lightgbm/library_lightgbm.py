import numpy as np
from lightgbm import LGBMRegressor, early_stopping
from sklearn.datasets import make_friedman1
from sklearn.model_selection import train_test_split

# ---- 1. A bigger table: 3,000 rows and 10 inputs. Only the first 5 inputs matter; the last 5 are pure noise ----
X, y = make_friedman1(n_samples=3000, n_features=10, noise=1.0, random_state=0)
X_rest, X_test, y_rest, y_test = train_test_split(X, y, test_size=0.2, random_state=0)                # 600 rows for the final test
X_train, X_valid, y_train, y_valid = train_test_split(X_rest, y_rest, test_size=0.25, random_state=0)  # 600 rows to decide when to stop


def rmse(model, inputs, answers):
    return np.sqrt(np.mean((answers - model.predict(inputs)) ** 2))    # the typical size of an error


def fit(num_leaves=15, inputs=X_train, valid=X_valid):
    model = LGBMRegressor(
        n_estimators=2000,        # the most trees; early stopping chooses the real number
        learning_rate=0.05,       # the share of every tree that is added
        num_leaves=num_leaves,    # the most leaves in one tree (LightGBM grows leaf by leaf)
        min_child_samples=20,     # the fewest rows in a leaf
        reg_lambda=1.0,           # the penalty on the leaf values
        min_split_gain=0.0,       # LightGBM's name for gamma
        max_bin=255,              # the number of bins for every input
        random_state=0, n_jobs=1, verbose=-1,
    )
    model.fit(inputs, y_train, eval_X=valid, eval_y=y_valid, callbacks=[early_stopping(50, verbose=False)])   # stop after 50 rounds without gain
    return model


model = fit()
print(f"always guessing the mean: typical error {np.sqrt(np.mean((y_test - y_train.mean()) ** 2)):.2f}")
print(f"LightGBM, stopped at {model.best_iteration_} trees: typical error {rmse(model, X_test, y_test):.2f}")

# ---- 2. The size of the trees: here, small trees with many rounds are the best ----
print("\nleaves per tree   trees used   typical error on the test rows")
for num_leaves in (4, 15, 63):
    other = fit(num_leaves)
    print(f"{num_leaves:15d}   {other.best_iteration_:10d}   {rmse(other, X_test, y_test):.2f}")

# ---- 3. Which inputs did the trees ask about? ----
print("\nquestions asked about each of the 10 inputs:", model.feature_importances_)

# ---- 4. Missing values need no special care: an empty cell is sent to the side that works better ----
holes = np.random.default_rng(0).random(X.shape) < 0.1          # one cell in ten is lost
X_holes = np.where(holes, np.nan, X)
train_holes, test_holes = train_test_split(X_holes, test_size=0.2, random_state=0)
fit_holes, valid_holes = train_test_split(train_holes, test_size=0.25, random_state=0)
with_holes = fit(inputs=fit_holes, valid=valid_holes)
print(f"with one cell in ten missing: typical error {rmse(with_holes, test_holes, y_test):.2f}")
