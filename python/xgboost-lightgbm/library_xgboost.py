import numpy as np
from xgboost import XGBRegressor

# ---- 1. The data of the playground: 40 points on a wavy curve. Every fourth point is a test point ----
rng = np.random.default_rng(1)
x = rng.uniform(0, 5, size=40)
y = 20 + 15 * np.sin(1.3 * x) + rng.normal(0, 4, size=40)

is_test = np.arange(40) % 4 == 3
x_train, y_train = x[~is_test].reshape(-1, 1), y[~is_test]
x_test, y_test = x[is_test].reshape(-1, 1), y[is_test]


def loss(model, inputs, answers):
    return np.mean((answers - model.predict(inputs)) ** 2)


def count_leaves(model):
    return sum(tree.count("leaf") for tree in model.get_booster().get_dump())   # every tree as text; count the word "leaf"


# ---- 2. The two extra settings: lambda (reg_lambda) and gamma ----
print("lambda   gamma   training loss   test loss   leaves in all 100 trees")
models = {}
for reg_lambda, gamma in ((0, 0), (1, 0), (10, 0), (20, 0), (1, 10), (1, 50), (1, 100)):
    model = XGBRegressor(
        n_estimators=100,        # number of trees
        learning_rate=0.3,       # the share of every tree that is added
        max_depth=3,             # depth of every tree
        reg_lambda=reg_lambda,   # the penalty on the leaf values
        gamma=gamma,             # the smallest gain that a question must bring
        tree_method="exact",     # try every gap between two points (the default "hist" uses bins)
    )
    model.fit(x_train, y_train)
    models[(reg_lambda, gamma)] = model
    print(f"{reg_lambda:6d}   {gamma:5d}   {loss(model, x_train, y_train):13.2f}   {loss(model, x_test, y_test):9.2f}   {count_leaves(model):6d}")

# ---- 3. The default search uses bins. On 30 points the model differs a little; on big data it is much faster ----
with_bins = XGBRegressor(n_estimators=100, learning_rate=0.3, max_depth=3, reg_lambda=1, gamma=10).fit(x_train, y_train)
print(f"\nthe default search with bins, lambda 1, gamma 10: test loss {loss(with_bins, x_test, y_test):.2f}")

# ---- 4. Early stopping: keep some points aside and stop when they stop getting better ----
is_valid = np.arange(40) % 4 == 2                     # another quarter, only used to decide when to stop
x_fit, y_fit = x[~is_test & ~is_valid].reshape(-1, 1), y[~is_test & ~is_valid]
x_valid, y_valid = x[is_valid].reshape(-1, 1), y[is_valid]

careful = XGBRegressor(n_estimators=500, learning_rate=0.1, max_depth=3, early_stopping_rounds=10)
careful.fit(x_fit, y_fit, eval_set=[(x_valid, y_valid)], verbose=False)
print(f"early stopping: asked for 500 trees, the best model has {careful.best_iteration + 1}")
print(f"test loss of that model: {loss(careful, x_test, y_test):.2f}")
