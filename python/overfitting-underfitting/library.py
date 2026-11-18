import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures

# The same data and the same split as before
rng = np.random.default_rng(1)
x = rng.uniform(0, 5, size=40)
y = 20 + 15 * np.sin(1.3 * x) + rng.normal(0, 4, size=40)
X = x.reshape(-1, 1)                         # scikit-learn wants a table with one column

X_train, y_train = X[:20], y[:20]
X_test, y_test = X[20:], y[20:]

print("degree   training loss   test loss")
losses = {}
for degree in (1, 3, 9):
    # A pipeline does two things in a row: make the powers of x, then fit a linear model to them
    model = make_pipeline(PolynomialFeatures(degree), LinearRegression())
    model.fit(X_train, y_train)

    train_loss = mean_squared_error(y_train, model.predict(X_train))
    test_loss = mean_squared_error(y_test, model.predict(X_test))
    losses[degree] = (train_loss, test_loss)
    print(f"{degree:4d}   {train_loss:13.2f}   {test_loss:9.2f}")
