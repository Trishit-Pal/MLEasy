import numpy as np
from sklearn.tree import DecisionTreeRegressor       # the small tree comes from scikit-learn. Boosting is written by hand.

# ---- 1. The data: 40 points on a wavy curve with noise. Every fourth point is kept aside as a test point ----
rng = np.random.default_rng(1)
x = rng.uniform(0, 5, size=40)
y = 20 + 15 * np.sin(1.3 * x) + rng.normal(0, 4, size=40)

is_test = np.arange(40) % 4 == 3
x_train, y_train = x[~is_test].reshape(-1, 1), y[~is_test]      # 30 points to learn from
x_test, y_test = x[is_test].reshape(-1, 1), y[is_test]          # 10 points to judge the model

learning_rate = 0.1                                  # the share of every tree that is added

# ---- 2. Start from the mean of the answers ----
start = y_train.mean()
prediction = np.full(len(y_train), start)
test_prediction = np.full(len(y_test), start)

trees = []
test_losses = [np.mean((y_test - test_prediction) ** 2)]

print("start: every prediction is the mean,", round(start, 2))
print("trees   training loss   test loss")
print(f"{0:5d}   {np.mean((y_train - prediction) ** 2):13.2f}   {test_losses[0]:9.2f}")
for number in range(1, 101):
    residual = y_train - prediction                  # 3. the errors that are left
    tree = DecisionTreeRegressor(max_depth=2).fit(x_train, residual)   # 4. a small tree learns these errors
    prediction += learning_rate * tree.predict(x_train)                # 5. add a small share of the tree
    test_prediction += learning_rate * tree.predict(x_test)
    trees.append(tree)
    test_losses.append(np.mean((y_test - test_prediction) ** 2))
    if number in (1, 2, 5, 10, 20, 40, 100):
        print(f"{number:5d}   {np.mean((y_train - prediction) ** 2):13.2f}   {test_losses[-1]:9.2f}")


def predict(new_x, number_of_trees=len(trees)):
    """The start value plus a share of each of the first trees."""
    new_x = np.asarray(new_x, dtype=float).reshape(-1, 1)
    answer = np.full(len(new_x), start)
    for tree in trees[:number_of_trees]:
        answer += learning_rate * tree.predict(new_x)
    return answer


best = int(np.argmin(test_losses))
print(f"\nthe test loss is lowest with {best} trees: {test_losses[best]:.2f}")
print("predictions for x = 1 and x = 4 with all 100 trees:", predict([1.0, 4.0]).round(2))
print(f"predictions for x = 1 and x = 4 with {best} trees      :", predict([1.0, 4.0], best).round(2))
