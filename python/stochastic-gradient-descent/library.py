import numpy as np
from sklearn.linear_model import LinearRegression, SGDRegressor
from sklearn.preprocessing import StandardScaler

# The same data as before
rng = np.random.default_rng(0)
hours = rng.uniform(0.5, 5, size=30)
score = 10 + 8 * hours + rng.normal(0, 4, size=30)

X = StandardScaler().fit_transform(hours.reshape(-1, 1))    # scale the input (the same scaling as by hand)

model = SGDRegressor(
    learning_rate="constant", eta0=0.01,    # a learning rate that never changes
    penalty=None,                           # no extra rules: plain linear regression
    max_iter=200, tol=None,                 # 200 epochs
    random_state=0,                         # the same shuffling every time we run this
)
model.fit(X, score)                         # SGDRegressor takes one student per update

exact = LinearRegression().fit(X, score)    # the exact answer, to compare with

print(f"SGDRegressor:      w = {model.coef_[0]:6.3f}   b = {model.intercept_[0]:6.3f}")
print(f"exact answer:      w = {exact.coef_[0]:6.3f}   b = {exact.intercept_:6.3f}")
