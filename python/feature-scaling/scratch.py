import numpy as np

# ---- 1. The data: 40 people ----
rng = np.random.default_rng(3)
age = rng.uniform(20, 60, size=40)                                                       # years
salary = np.clip(20000 + 1500 * (age - 20) + rng.normal(0, 12000, size=40), 15000, None) # rupees a month

print(f"age:    from {age.min():8.1f} to {age.max():8.1f}")
print(f"salary: from {salary.min():8.1f} to {salary.max():8.1f}")

# ---- 2. Min-max scaling: the smallest value becomes 0, the largest becomes 1 ----
def min_max_scale(values):
    return (values - values.min()) / (values.max() - values.min())

# ---- 3. Standard scaling: the mean becomes 0, the spread becomes 1 ----
def standard_scale(values):
    return (values - values.mean()) / values.std()

age_minmax, salary_minmax = min_max_scale(age), min_max_scale(salary)
age_standard, salary_standard = standard_scale(age), standard_scale(salary)

print("after min-max scaling")
print(f"  age:    from {age_minmax.min():5.2f} to {age_minmax.max():5.2f}")
print(f"  salary: from {salary_minmax.min():5.2f} to {salary_minmax.max():5.2f}")
print("after standard scaling")
print(f"  age:    mean {abs(age_standard.mean()):4.2f}, spread {age_standard.std():4.2f}, from {age_standard.min():5.2f} to {age_standard.max():5.2f}")
print(f"  salary: mean {abs(salary_standard.mean()):4.2f}, spread {salary_standard.std():4.2f}, from {salary_standard.min():5.2f} to {salary_standard.max():5.2f}")

# ---- 4. One-hot encoding: turn words into columns of 0 and 1 ----
city = np.array(["Pune", "Delhi", "Goa", "Delhi", "Pune"])
names = np.unique(city)                                   # the different cities, in alphabetical order
one_hot = (city[:, None] == names[None, :]).astype(int)   # one column per city: 1 where the row is that city

print("one-hot encoding of", list(city))
print("  columns:", list(names))
for row in one_hot:
    print("  ", row)
