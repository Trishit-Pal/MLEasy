"""One full project: will a customer leave? Run make_data.py first, it makes customers.csv."""
import csv
import json
from pathlib import Path

import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

HERE = Path(__file__).parent                       # the folder of this file

# ==== Step 1: look at the data ====
print("Step 1: look at the data")
with open(HERE / "customers.csv", newline="", encoding="utf-8") as file:
    rows = list(csv.DictReader(file))              # one dictionary per customer: column name -> text
print(f"{len(rows)} customers, {len(rows[0])} columns")
for name in rows[0]:
    empty = sum(row[name] == "" for row in rows)   # count the empty cells of this column
    print(f"  {name:<24} first row: {rows[0][name]:<8} empty cells: {empty}")
y = np.array([row["left"] == "yes" for row in rows], dtype=int)   # the answer: 1 = left, 0 = stayed
print(f"share of customers who left: {y.mean():.3f}")

# The inputs we use. Not used: customer_id (a random number) and left (the answer).
NUMBERS = ["age", "months_as_customer", "monthly_fee", "support_calls", "hours_used_last_month"]
GROUPS = ["plan", "contract", "payment", "region"]
LEAK = "days_since_last_payment"                   # only known after a customer has left (see step 5)
COLUMNS = NUMBERS + GROUPS + [LEAK]


def cell(name, text):
    if name in GROUPS:
        return text                                # words stay words; an empty cell stays ""
    return float(text) if text else np.nan         # numbers become numbers; an empty cell becomes np.nan


X = np.array([[cell(name, row[name]) for name in COLUMNS] for row in rows], dtype=object)

# ==== Step 2: split first ====
print("\nStep 2: split first")
train, test = train_test_split(np.arange(len(y)), test_size=0.25, stratify=y, random_state=0)
X_train, y_train = X[train], y[train]              # everything below learns only from these rows
X_test, y_test = X[test], y[test]                  # these rows are locked away until step 7
print(f"training rows: {len(train)}, share who left: {y_train.mean():.3f}")
print(f"test rows:     {len(test)}, share who left: {y_test.mean():.3f}")

# ==== Step 3: a baseline ====
print("\nStep 3: a baseline")
folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=0)   # the same 5 folds for every model
always_stays = DummyClassifier(strategy="most_frequent")            # always says the most common answer
baseline = cross_val_score(always_stays, X_train, y_train, cv=folds).mean()
print(f'always "stays": accuracy {baseline:.3f}. Every model must beat this.')


# ==== Step 4: clean, encode and scale inside a pipeline ====
def preparation(numbers):
    where = [COLUMNS.index(name) for name in numbers]                # column positions in X
    groups = [COLUMNS.index(name) for name in GROUPS]
    return ColumnTransformer([
        ("numbers", make_pipeline(SimpleImputer(strategy="median"),     # fill empty cells with the median
                                  StandardScaler()), where),            # then mean 0, spread 1
        ("groups", make_pipeline(SimpleImputer(missing_values="", strategy="constant", fill_value="unknown"),
                                 OneHotEncoder(handle_unknown="ignore")), groups),   # one column per word
    ])                                                                  # columns not listed are dropped


print("\nStep 4: clean, encode and scale inside a pipeline")
prepare = preparation(NUMBERS)
ready = prepare.fit_transform(X_train)             # learns medians, means and words from the training rows only
print(f"{len(NUMBERS)} number columns and {len(GROUPS)} word columns become {ready.shape[1]} number columns")
print(f"median age used for empty cells: {prepare.named_transformers_['numbers'][0].statistics_[0]:.1f}")

# ==== Step 5: three models with cross-validation ====
print("\nStep 5: three models with cross-validation (accuracy on each of the 5 folds)")
models = {
    "logistic regression": LogisticRegression(max_iter=1000),
    "random forest": RandomForestClassifier(n_estimators=200, min_samples_leaf=5, random_state=0),
    "gradient boosting": GradientBoostingClassifier(random_state=0),
}
cv_scores = {}
for name, model in models.items():
    scores = cross_val_score(make_pipeline(preparation(NUMBERS), model), X_train, y_train, cv=folds)
    cv_scores[name] = scores
    print(f"  {name:<20} {' '.join(f'{s:.3f}' for s in scores)}   mean {scores.mean():.3f}")

# A warning sign: the same forest, also given the column that leaks the answer
forest = RandomForestClassifier(n_estimators=200, min_samples_leaf=5, random_state=0)
with_leak = cross_val_score(make_pipeline(preparation(NUMBERS + [LEAK]), forest), X_train, y_train, cv=folds)
print(f"  random forest + {LEAK}: mean {with_leak.mean():.3f}   <- far better than all others: a warning sign")

# ==== Step 6: tune one model ====
print("\nStep 6: tune gradient boosting")
pipeline = Pipeline([("prepare", preparation(NUMBERS)), ("model", GradientBoostingClassifier(random_state=0))])
settings = {"model__n_estimators": [100, 200, 400], "model__max_depth": [1, 2, 3]}
search = GridSearchCV(pipeline, settings, cv=folds)  # 9 settings x 5 folds, on the training rows only
search.fit(X_train, y_train)                         # then trains the best one again on all training rows
for depth in settings["model__max_depth"]:
    means = search.cv_results_["mean_test_score"][search.cv_results_["param_model__max_depth"] == depth]
    print(f"  depth {depth}: " + "   ".join(f"{t} trees {m:.3f}" for t, m in zip(settings["model__n_estimators"], means)))
best = search.best_params_
print(f"best: {best['model__n_estimators']} trees of depth {best['model__max_depth']}, "
      f"mean accuracy {search.best_score_:.3f}")

# ==== Step 7: the final test, once ====
print("\nStep 7: the final test, once")
chances = search.predict_proba(X_test)[:, 1]     # the chance of leaving for each test customer
said_leave = chances >= 0.5                       # threshold 0.5
test_accuracy = np.mean(said_leave == y_test)
test_baseline = np.mean(y_test == 0)              # always "stays", on the same rows
print(f"accuracy on the {len(y_test)} test rows: {test_accuracy:.3f} (always \"stays\": {test_baseline:.3f})")

# ==== Step 8: look at the mistakes ====
print("\nStep 8: look at the mistakes")


def mistakes(threshold):
    said = chances >= threshold
    tp, fp = np.sum(said & (y_test == 1)), np.sum(said & (y_test == 0))
    fn, tn = np.sum(~said & (y_test == 1)), np.sum(~said & (y_test == 0))
    return {"tp": int(tp), "fp": int(fp), "fn": int(fn), "tn": int(tn)}


for threshold in (0.5, 0.3):
    m = mistakes(threshold)
    print(f"threshold {threshold}: true positives = {m['tp']}, false positives = {m['fp']}, "
          f"false negatives = {m['fn']}, true negatives = {m['tn']}")
    print(f"  precision {m['tp'] / (m['tp'] + m['fp']):.3f}, recall {m['tp'] / (m['tp'] + m['fn']):.3f}")
at_half = mistakes(0.5)

# ==== Step 9: what to tell the person who asked ====
print("\nStep 9: what to tell the person who asked")
for threshold in (0.5, 0.3):
    m = mistakes(threshold)
    found = round(100 * m["tp"] / (m["tp"] + m["fn"]))     # the recall, as "out of 100"
    right = round(100 * m["tp"] / (m["tp"] + m["fp"]))     # the precision, as "out of 100"
    print(f"With threshold {threshold}:")
    print(f"  of 100 customers who will leave, the model warns about {found}.")
    print(f"  of 100 warnings, {right} are about customers who really leave.")

# ==== Save the results for the playground on the website ====
results = {
    "baseline": round(baseline, 4),
    "models": [{"name": name, "folds": [round(s, 4) for s in scores]} for name, scores in cv_scores.items()],
    "leak": {"with": [round(s, 4) for s in with_leak], "without": [round(s, 4) for s in cv_scores["random forest"]]},
    "test": {
        "accuracy": round(float(test_accuracy), 4),
        "baseline": round(float(test_baseline), 4),
        "at_half": at_half,
        "labels": y_test.tolist(),
        "chances": [round(float(c), 6) for c in chances],
    },
}
(HERE / "results.json").write_text(json.dumps(results, indent=1), encoding="utf-8", newline="\n")
