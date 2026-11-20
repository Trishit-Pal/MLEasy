"""The library examples must show what the lesson says, on the data of the graph."""
import json
from pathlib import Path

import numpy as np
from sklearn.ensemble import GradientBoostingRegressor

ROOT = Path(__file__).resolve().parents[2]


def check(results: dict) -> None:
    xgb, lgb, compare = results["library_xgboost"], results["library_lightgbm"], results["compare"]

    # the XGBoost example uses the wavy data of the graph
    wavy = json.loads((ROOT / "src" / "data" / "datasets" / "wavy.json").read_text(encoding="utf-8"))
    assert np.allclose(xgb["x"], [p["x"] for p in wavy]) and np.allclose(xgb["y"], [p["y"] for p in wavy]), "not the wavy data"

    # without lambda and gamma, XGBoost is plain gradient boosting: the same predictions as scikit-learn
    plain = GradientBoostingRegressor(n_estimators=100, learning_rate=0.3, max_depth=3, criterion="squared_error", random_state=0)
    plain.fit(xgb["x_train"], xgb["y_train"])
    everywhere = xgb["x"].reshape(-1, 1)
    assert np.allclose(xgb["models"][(0, 0)].predict(everywhere), plain.predict(everywhere), atol=1e-2), "XGBoost without penalties differs from gradient boosting"

    # what the lesson says about the two settings
    loss, leaves, models = xgb["loss"], xgb["count_leaves"], xgb["models"]
    test_loss = {key: loss(model, xgb["x_test"], xgb["y_test"]) for key, model in models.items()}
    assert test_loss[(20, 0)] < test_loss[(0, 0)] - 3, "a big lambda should end with a lower test loss"
    assert test_loss[(1, 10)] < test_loss[(1, 0)] - 3, "gamma 10 should end with a lower test loss"
    assert leaves(models[(1, 10)]) < leaves(models[(1, 0)]) / 3, "gamma should remove most of the leaves"
    assert test_loss[(1, 100)] > test_loss[(1, 10)] + 5, "a gamma that is too big should underfit"

    # LightGBM: far better than guessing the mean, and it asks mostly about the 5 inputs that matter
    guess = np.sqrt(np.mean((lgb["y_test"] - lgb["y_train"].mean()) ** 2))
    assert lgb["rmse"](lgb["model"], lgb["X_test"], lgb["y_test"]) < guess / 3
    asked = lgb["model"].feature_importances_
    assert asked[:5].min() > asked[5:].max(), "the useful inputs should be asked about most"
    assert lgb["rmse"](lgb["with_holes"], lgb["test_holes"], lgb["y_test"]) < guess / 2, "missing values should not break the model"

    # the comparison: every ensemble beats the single tree
    accuracy = compare["accuracy"]
    for name, value in accuracy.items():
        assert 0.5 < value <= 1, name
        if name != "one decision tree":
            assert value > accuracy["one decision tree"] + 0.02, f"{name} should beat one tree"
