import numpy as np
from sklearn.linear_model import ElasticNet, Lasso, LinearRegression, Ridge
from sklearn.metrics import mean_squared_error
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import MinMaxScaler, PolynomialFeatures, StandardScaler

# ---- 1. The same data as before ----
rng = np.random.default_rng(1)
x = rng.uniform(0, 5, size=40)
y = 20 + 15 * np.sin(1.3 * x) + rng.normal(0, 4, size=40)
X_train, y_train, X_test, y_test = x[:15].reshape(-1, 1), y[:15], x[15:].reshape(-1, 1), y[15:]


def curve_model(last_step):
    """Squeeze x into -1..1, make the nine powers, scale every column, then fit the linear model."""
    return make_pipeline(MinMaxScaler(feature_range=(-1, 1)), PolynomialFeatures(9, include_bias=False), StandardScaler(), last_step)


# ---- 2. The same curve with different penalties ----
models = {
    "no penalty": curve_model(LinearRegression()),
    "ridge, alpha 0.01": curve_model(Ridge(alpha=0.01)),
    "ridge, alpha 100": curve_model(Ridge(alpha=100)),
    "lasso, alpha 0.1": curve_model(Lasso(alpha=0.1, max_iter=1_000_000, tol=1e-10)),
    "lasso, alpha 1": curve_model(Lasso(alpha=1.0, max_iter=1_000_000, tol=1e-10)),
    "elastic net, alpha 1": curve_model(ElasticNet(alpha=1.0, l1_ratio=0.5, max_iter=1_000_000, tol=1e-10)),
}

print("model                  training loss   test loss   weights that are 0")
for name, model in models.items():
    model.fit(X_train, y_train)
    weights = model[-1].coef_                      # model[-1] is the last step of the pipeline
    train_loss = mean_squared_error(y_train, model.predict(X_train))
    test_loss = mean_squared_error(y_test, model.predict(X_test))
    print(f"{name:20s} {train_loss:15.2f} {test_loss:11.2f} {np.sum(weights == 0):20d}")

print("\nweights of lasso, alpha 1:", " ".join(f"{v + 0:7.2f}" for v in models["lasso, alpha 1"][-1].coef_))   # "+ 0" prints -0.00 as 0.00
