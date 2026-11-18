import numpy as np
from scipy.stats import loguniform, randint
from sklearn.linear_model import Ridge
from sklearn.model_selection import GridSearchCV, PredefinedSplit, RandomizedSearchCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MinMaxScaler, PolynomialFeatures

# The same data and the same three groups as before
rng = np.random.default_rng(1)
x = rng.uniform(0, 5, size=40)
y = 20 + 15 * np.sin(1.3 * x) + rng.normal(0, 4, size=40)
X = x.reshape(-1, 1)

# Tell scikit-learn which rows are for training (-1) and which are for validation (0)
split = PredefinedSplit([-1] * 20 + [0] * 10)

model = Pipeline([
    ("scale", MinMaxScaler(feature_range=(-1, 1))),          # squeeze x into -1..1
    ("powers", PolynomialFeatures(include_bias=False)),      # make x, x^2, x^3, ...
    ("ridge", Ridge()),                                      # fit the weights, with a ridge penalty
])

# ---- Grid search ----
grid = GridSearchCV(
    model,
    {"powers__degree": [1, 3, 5, 7, 9, 12], "ridge__alpha": [0.0001, 0.01, 1, 100]},
    cv=split, scoring="neg_mean_squared_error", refit=False,
)
grid.fit(X[:30], y[:30])
print(f"grid search, 24 tries:   best validation loss {-grid.best_score_:.2f} "
      f"with degree {grid.best_params_['powers__degree']} and ridge {grid.best_params_['ridge__alpha']}")

# ---- Random search ----
random = RandomizedSearchCV(
    model,
    {"powers__degree": randint(1, 13), "ridge__alpha": loguniform(1e-4, 1e3)},
    n_iter=24, cv=split, scoring="neg_mean_squared_error", refit=False, random_state=0,
)
random.fit(X[:30], y[:30])
print(f"random search, 24 tries: best validation loss {-random.best_score_:.2f} "
      f"with degree {random.best_params_['powers__degree']} and ridge {random.best_params_['ridge__alpha']:.4f}")
