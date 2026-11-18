import numpy as np
from sklearn.preprocessing import MinMaxScaler, OneHotEncoder, StandardScaler

# The same data as before
rng = np.random.default_rng(3)
age = rng.uniform(20, 60, size=40)
salary = np.clip(20000 + 1500 * (age - 20) + rng.normal(0, 12000, size=40), 15000, None)
X = np.column_stack([age, salary])            # a table: one row per person, columns "age" and "salary"

X_train, X_test = X[:30], X[30:]              # scalers must learn their numbers from the training rows only

minmax = MinMaxScaler().fit(X_train)          # fit: find the smallest and largest value of each column
standard = StandardScaler().fit(X_train)      # fit: find the mean and the spread of each column

def show(label, row):
    print(f"{label:28s} age = {row[0]:8.2f}   salary = {row[1]:9.2f}")

show("first test person, raw:", X_test[0])
show("  after min-max scaling:", minmax.transform(X_test[:1])[0])        # transform: use the numbers found by fit
show("  after standard scaling:", standard.transform(X_test[:1])[0])

# For comparison with the from-scratch code: scale all 40 rows at once
age_minmax, salary_minmax = MinMaxScaler().fit_transform(X).T
age_standard, salary_standard = StandardScaler().fit_transform(X).T

# One-hot encoding
city = np.array(["Pune", "Delhi", "Goa", "Delhi", "Pune"]).reshape(-1, 1)
encoder = OneHotEncoder(sparse_output=False).fit(city)
one_hot = encoder.transform(city).astype(int)

print("one-hot columns:", list(encoder.categories_[0]))
for row in one_hot:
    print("  ", row)
