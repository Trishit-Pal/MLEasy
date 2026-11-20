from lightgbm import LGBMClassifier
from sklearn.datasets import make_classification
from sklearn.ensemble import AdaBoostClassifier, GradientBoostingClassifier, HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

# ---- 1. A table with two groups: 4,000 rows, 20 inputs (8 useful ones). 5% of the rows get a random group ----
X, y = make_classification(
    n_samples=4000, n_features=20, n_informative=8, n_redundant=2,
    flip_y=0.05, class_sep=0.8, random_state=0,
)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=0)

# ---- 2. Every model of this section, with 200 trees where it has trees ----
models = {
    "one decision tree": DecisionTreeClassifier(random_state=0),
    "random forest": RandomForestClassifier(n_estimators=200, random_state=0),
    "AdaBoost (stumps)": AdaBoostClassifier(DecisionTreeClassifier(max_depth=1), n_estimators=200, random_state=0),
    "gradient boosting (scikit-learn)": GradientBoostingClassifier(n_estimators=200, learning_rate=0.1, max_depth=3, random_state=0),
    "gradient boosting with bins (scikit-learn)": HistGradientBoostingClassifier(max_iter=200, learning_rate=0.1, random_state=0),
    "XGBoost": XGBClassifier(n_estimators=200, learning_rate=0.1, max_depth=6, random_state=0, n_jobs=1),
    "LightGBM": LGBMClassifier(n_estimators=200, learning_rate=0.1, num_leaves=31, random_state=0, n_jobs=1, verbose=-1),
}

accuracy = {}
print("model                                        right on the training rows   right on the test rows")
for name, model in models.items():
    model.fit(X_train, y_train)
    accuracy[name] = model.score(X_test, y_test)
    print(f"{name:42s}   {model.score(X_train, y_train):26.3f}   {accuracy[name]:22.3f}")
