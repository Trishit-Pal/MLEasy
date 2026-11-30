"""The library examples must show what the lesson says, on the data of the graph."""
import json
from pathlib import Path

import numpy as np
from sklearn.ensemble import GradientBoostingRegressor

ROOT = Path(__file__).resolve().parents[2]


# numbers of the math section
def math_section_numbers(results: dict) -> None:
    import xgboost
    from xgboost import XGBRegressor

    # the four points of the gradient boosting lesson; XGBoost starts from their mean, 7, so the errors are -5, -3, 3, 5
    X, y = np.array([[1.0], [2.0], [3.0], [4.0]]), np.array([2.0, 4.0, 10.0, 12.0])

    def one_tree(**settings):
        model = XGBRegressor(n_estimators=1, max_depth=1, **settings)       # only the settings that the page names
        return model.fit(X, y).get_booster()

    booster = one_tree(learning_rate=1, reg_lambda=0)
    assert json.loads(booster.save_config())["learner"]["learner_model_param"]["base_score"] == "[7E0]"
    assert y.mean() == 7                                  # the mean of the answers 2, 4, 10 and 12 (step 3)
    r = y - 7
    assert list(r) == [-5, -3, 3, 5]
    # XGBoost's defaults: lambda 1, gamma 0, learning rate 0.3
    defaults = json.loads(XGBRegressor().fit(X, y).get_booster().save_config())["learner"]["gradient_booster"]["tree_train_param"]
    assert defaults["lambda"] == "1" and defaults["gamma"] == "0" and round(float(defaults["eta"]), 6) == 0.3

    # 1. the objective of one leaf with the errors -5 and -3, lambda 2 (gamma 0): w = -2 against w = -4
    def objective(w, lam=2):
        return sum(0.5 * (e - w) ** 2 for e in (-5, -3)) + 0.5 * lam * w ** 2

    assert (-5 + 2, -3 + 2) == (-3, -1) and 0.5 * 9 + 0.5 * 1 == 5 and 0.5 * 2 * (-2) ** 2 == 4 and objective(-2) == 9
    assert (-5 + 4, -3 + 4) == (-1, 1) and 0.5 + 0.5 == 1 and 0.5 * 2 * (-4) ** 2 == 16 and objective(-4) == 17

    # 2. g = prediction - answer and h = 1 for the half squared error; XGBoost's own squared error gives the same model
    g = 7 - np.array([2.0, 4.0])
    assert list(g) == [5, 3] and list(g) == list(-r[:2]) and g.sum() == 8
    G, H = 8, 2
    data = xgboost.DMatrix(X, label=y)
    params = {"max_depth": 2, "eta": 0.3, "lambda": 1, "tree_method": "exact", "base_score": 7.0}
    by_hand = xgboost.train(params, data, 5, obj=lambda p, d: (p - d.get_label(), np.ones_like(p)))
    built_in = xgboost.train({**params, "objective": "reg:squarederror"}, data, 5)
    assert np.allclose(by_hand.predict(data), built_in.predict(data))

    # 3. the best leaf value -G / (H + lambda) is the lowest point of the parabola G w + (H + lambda) w^2 / 2
    assert -G / (H + 0) == -4 and -G / (H + 2) == -2 and (-5 + -3) / (2 + 2) == -2
    assert 200 + 2 == 202 and round(2 / (2 + 2), 10) == 0.5                  # a big leaf hardly feels lambda = 2, a small one halves
    assert 0.5 * (25 + 9) == 17 and all(objective(w) == 17 + 8 * w + 2 * w ** 2 for w in (-4, -3, -2, -1, 0, 1))
    assert 8 * -2 + 2 * 4 == -8 and 8 * -4 + 2 * 16 == 0 and 17 - 8 == 9 and 17 + 0 == 17
    assert 8 + 4 * -2 == 0                                                    # the slope G + (H + lambda) w is 0 at w = -2
    assert min(range(-60, 1), key=lambda k: objective(k / 10)) == -20        # really the lowest of many tried values
    leaves = lambda dump: [float(part.split("leaf=")[1].split(",")[0]) for part in dump.split("\n") if "leaf=" in part]
    assert leaves(booster.get_dump(with_stats=True)[0]) == [-4, 4]
    with_lambda = one_tree(learning_rate=1, reg_lambda=2).get_dump(with_stats=True)[0]
    assert leaves(with_lambda) == [-2, 2]
    # XGBoost multiplies w by the learning rate afterwards: with its default 0.3 it stores 0.3 * (-2) = -0.6
    assert round(0.3 * -2, 10) == -0.6 and np.allclose(leaves(one_tree(reg_lambda=2).get_dump()[0]), [-0.6, 0.6])

    # 4. the score G^2 / (H + lambda), the lowest point -G^2 / (2 (H + lambda)), and the gain of the question x <= 2.5
    assert 8 ** 2 / 2 == 32 and (-8) ** 2 == 64 and 64 / 4 == 16 and -0.5 * 64 / 4 == -8
    assert 32 + 32 - 0 == 64 and 16 + 16 - 0 == 32
    assert "gain=64," in booster.get_dump(with_stats=True)[0] and "gain=32," in with_lambda

    # 5. the price: XGBoost keeps the question when the gain without the half is at least gamma
    count = lambda booster: booster.get_dump()[0].count("leaf")
    assert count(one_tree(reg_lambda=0, gamma=60)) == 2 and count(one_tree(reg_lambda=0, gamma=70)) == 1
    assert count(one_tree(reg_lambda=0, gamma=64)) == 2 and count(one_tree(reg_lambda=0, gamma=64.1)) == 1
    assert 0.5 * 64 < 60                                                      # with the half, gamma 60 would remove it


def check(results: dict) -> None:
    math_section_numbers(results)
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
