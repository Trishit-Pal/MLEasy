import numpy as np
import pandas as pd
from scipy import stats

# ---- 1. One list in pandas ----
minutes = pd.Series([12, 14, 15, 16, 18, 18, 22, 25, 31], name="minutes")
print(minutes.describe())                       # its "std" divides by n - 1
print("median", minutes.median(), "| modes", minutes.mode().tolist())
print(f"pandas .std() divides by n - 1: {minutes.std():.4f}")
print(f"np.std divides by n:            {np.std(minutes):.4f}")
print("quantiles", minutes.quantile([0.25, 0.75, 0.9]).round(4).tolist())

# scipy.stats.skew divides by n, as the math section; pandas .skew() corrects for small samples
skewness = stats.skew(minutes)
print(f"skewness: scipy.stats.skew {skewness:.4f}, pandas .skew() {minutes.skew():.4f}")
kurtosis = stats.kurtosis(minutes)              # 0 for a bell curve (it subtracts 3)
# pandas .kurt() also subtracts 3, but corrects for small samples
print(f"kurtosis: scipy.stats.kurtosis {kurtosis:.4f}, pandas .kurt() {minutes.kurt():.4f}")

# ---- 2. Two lists: covariance and correlation ----
students = pd.DataFrame({"hours": [1, 2, 3, 4, 5], "score": [50, 70, 80, 70, 80]})
print(students.cov())                           # divides by n - 1
print(students.corr())

# ---- 3. A first look at a table ----
table = pd.DataFrame({
    "minutes": [25, 12, 31, 16, 18, 22, 14, 18, 15],
    "transport": ["bus", "walk", "bus", "bike", "bus", "bus", "walk", "bike", "walk"],
    "year": [1, 2, 3, 1, 2, 3, 1, 2, 3],
    "sleep": [7.0, 8.5, 6.5, 8.0, None, 7.0, 9.0, 7.5, 8.0],   # one student did not answer
    "score": [61, 80, 55, 74, 70, 66, 85, 72, 77],
})
print("rows and columns:", table.shape)
print("missing values per column:")
print(table.isna().sum())
sleep = table["sleep"]
print(f"mean sleep with pandas: {sleep.mean():.4f}, over {sleep.count()} students")   # skips the empty cell
print("mean sleep with NumPy is a number:", not np.isnan(np.mean(sleep.to_numpy())))  # does not skip it
print(table.describe().round(2))
print(table["transport"].value_counts())
# a histogram as a table: each value goes into a bin of 5 minutes, and the bins are counted in order
print(pd.cut(table["minutes"], bins=[10, 15, 20, 25, 30, 35]).value_counts(sort=False))
print(table.groupby("transport")["minutes"].agg(["count", "mean", "median"]).round(2))
print(table[["minutes", "sleep", "score"]].corr().round(3))
