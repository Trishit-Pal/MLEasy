import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error
from sklearn.model_selection import KFold, cross_val_score, train_test_split

# The same data as before
rng = np.random.default_rng(0)
hours = rng.uniform(0.5, 5, size=30)
score = 10 + 8 * hours + rng.normal(0, 4, size=30)
X = hours.reshape(-1, 1)

# ---- One split ----
X_train, X_test, y_train, y_test = train_test_split(X, score, test_size=0.3, random_state=42)
model = LinearRegression().fit(X_train, y_train)            # fit on the training part only
print("One split")
print(f"  training loss = {mean_squared_error(y_train, model.predict(X_train)):6.2f}")
print(f"  test loss     = {mean_squared_error(y_test, model.predict(X_test)):6.2f}")

# ---- Five folds ----
order = np.random.default_rng(42).permutation(30)           # the same shuffle as in the from-scratch code
scores = cross_val_score(
    LinearRegression(), X[order], score[order],
    cv=KFold(n_splits=5),                                   # 5 folds, taken in order from the shuffled data
    scoring="neg_mean_squared_error",                       # scikit-learn gives the loss with a minus sign
)
fold_losses = -scores                                       # so we turn the sign around
print("Five folds")
for number, fold_loss in enumerate(fold_losses, start=1):
    print(f"  fold {number}: test loss = {fold_loss:6.2f}")
print(f"  average test loss = {fold_losses.mean():6.2f}")
