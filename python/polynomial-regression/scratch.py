import numpy as np

# ---- 1. The data: the speed of a car (km/h) and the distance it needs to stop (metres) ----
rng = np.random.default_rng(6)
speed = np.round(rng.uniform(10, 110, size=24), 1)
distance = np.round(np.maximum(0.28 * speed + speed ** 2 / 180 + rng.normal(0, 4, size=24), 1.0), 1)


def make_features(x, degree):
    """Builds the table of new inputs: one column for each power of x (1, x, x^2, ..., x^degree)."""
    columns = []
    for power in range(degree + 1):
        columns.append(x ** power)           # power 0 gives a column of ones: it carries the intercept
    return np.column_stack(columns)          # put the columns side by side


def fit(x, y, degree):
    """Finds the coefficients that make the curve as close to the points as possible."""
    table = make_features(x, degree)
    coefficients, *_ = np.linalg.lstsq(table, y, rcond=None)   # least squares: the same maths as linear regression
    return coefficients


def predict(coefficients, x):
    degree = len(coefficients) - 1
    return make_features(x, degree) @ coefficients             # multiply every column by its coefficient and add up


def mean_squared_error(prediction, answer):
    return np.mean((prediction - answer) ** 2)


# ---- 2. Fit a straight line (degree 1) and two curves (degree 2 and 3) ----
models = {}
for degree in (1, 2, 3):
    models[degree] = fit(speed, distance, degree)
    loss = mean_squared_error(predict(models[degree], speed), distance)
    numbers = ", ".join(f"{c:.5f}" for c in models[degree])
    print(f"degree {degree}:  loss = {loss:6.2f}   coefficients = {numbers}")

# ---- 3. Look at the table of new inputs for the first three cars ----
print("\nspeed, and the three columns the degree 2 model really sees:")
for row_speed, row in zip(speed[:3], make_features(speed[:3], 2)):
    print(f"  {row_speed:5.1f}  ->  {row[0]:.0f}, {row[1]:.1f}, {row[2]:.2f}")

# ---- 4. Predict the stopping distance at a speed inside the data, and at one outside it ----
for new_speed in (80.0, 130.0):
    answers = [predict(models[degree], np.array([new_speed]))[0] for degree in (1, 2, 3)]
    print(f"\nat {new_speed:.0f} km/h:  line = {answers[0]:.1f} m   degree 2 = {answers[1]:.1f} m   degree 3 = {answers[2]:.1f} m")
