import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error

# The same data as in the from-scratch code
rng = np.random.default_rng(0)
hours = rng.uniform(0.5, 5, size=30)
score = 10 + 8 * hours + rng.normal(0, 4, size=30)

X = hours.reshape(-1, 1)      # scikit-learn wants a table: one row per student, one column per input

model = LinearRegression()    # make an empty model
model.fit(X, score)           # training: find the best w and b for this data

print(f"slope w     = {model.coef_[0]:.3f}")      # coef_ holds one slope for each input column
print(f"intercept b = {model.intercept_:.3f}")
print(f"Predicted score for 3 hours of study: {model.predict([[3]])[0]:.3f}")
print(f"loss (mean squared error) = {mean_squared_error(score, model.predict(X)):.3f}")
