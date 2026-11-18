import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures

# ---- 1. The same data as before ----
rng = np.random.default_rng(6)
speed = np.round(rng.uniform(10, 110, size=24), 1)
distance = np.round(np.maximum(0.28 * speed + speed ** 2 / 180 + rng.normal(0, 4, size=24), 1.0), 1)

X = speed.reshape(-1, 1)        # scikit-learn wants the inputs as a table: one row for each car, one column

# ---- 2. PolynomialFeatures makes the new columns ----
maker = PolynomialFeatures(degree=2, include_bias=False)      # include_bias=False: no column of ones
print("names of the new columns:", maker.fit(X).get_feature_names_out(["speed"]))
print("first row:", maker.transform(X[:1])[0])

# ---- 3. A pipeline does both steps in one go: make the columns, then fit a linear regression ----
models = {}
for degree in (1, 2, 3):
    model = make_pipeline(PolynomialFeatures(degree, include_bias=False), LinearRegression())
    model.fit(X, distance)
    models[degree] = model
    loss = mean_squared_error(distance, model.predict(X))
    print(f"degree {degree}:  loss = {loss:6.2f}")

# ---- 4. The numbers that the degree 2 model learned ----
line = models[2].named_steps["linearregression"]
print(f"\ndegree 2:  intercept = {line.intercept_:.5f}   coefficients = {line.coef_[0]:.5f}, {line.coef_[1]:.5f}")

# ---- 5. Predict for new speeds ----
new_speeds = np.array([[80.0], [130.0]])
for degree in (1, 2, 3):
    at_80, at_130 = models[degree].predict(new_speeds)
    print(f"degree {degree}:  at 80 km/h = {at_80:.1f} m   at 130 km/h = {at_130:.1f} m")
