"""Makes the made-up table of this project: 2,000 customers of a pretend streaming service."""
import csv
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent                     # the folder of this file
ROOT = HERE.parent.parent                        # the website project, if this file is still inside it
SITE = ROOT / "public"                           # the files of the website
rng = np.random.default_rng(7)                   # a fixed seed: the same table every time
n = 2000

# ---- The columns we would really have about each customer ----
customer_id = rng.choice(np.arange(100000, 1000000), size=n, replace=False)   # a random number
age = rng.integers(18, 76, size=n)
months = rng.integers(1, 73, size=n)                                  # how long they have been a customer
plan = rng.choice(["basic", "standard", "premium"], size=n, p=[0.45, 0.35, 0.20])
base_fee = np.select([plan == "basic", plan == "standard"], [15, 35], 60)
monthly_fee = np.round(base_fee + rng.normal(0, 5, size=n), 2)
contract = rng.choice(["monthly", "yearly"], size=n, p=[0.6, 0.4])
payment = rng.choice(["card", "bank", "paper bill"], size=n, p=[0.5, 0.3, 0.2])
region = rng.choice(["north", "south", "east", "west"], size=n)       # has no effect at all
support_calls = rng.poisson(1.5, size=n)                              # calls to the help desk last year
hours = np.round(rng.gamma(2, 10, size=n), 1)                         # hours watched last month

# ---- Who leaves: a hidden rule plus chance ----
z = (-1.9
     + 2.0 * (contract == "monthly")
     - 0.05 * months
     + 2.5 * (support_calls >= 4)                                     # many calls: a sudden jump
     + 2.0 * (hours < 8)                                              # watches very little
     + 1.0 * (payment == "paper bill")
     + 0.05 * (monthly_fee - 35)
     + 1.5 * ((age < 25) & (contract == "monthly"))
     + 1.5 * (months <= 6))                                           # new customers leave more often
left = rng.random(n) < 1 / (1 + np.exp(-z))

# ---- A column that leaks the answer: it is only big because the customer has already left ----
days_since_last_payment = np.where(left, rng.integers(20, 150, size=n), rng.integers(0, 31, size=n))

# ---- Some cells are empty, as in real tables ----
age_text = np.where(rng.random(n) < 0.05, "", age.astype(str))
hours_text = np.where(rng.random(n) < 0.08, "", hours.astype(str))
payment_text = np.where(rng.random(n) < 0.03, "", payment)

header = ["customer_id", "age", "months_as_customer", "plan", "monthly_fee", "contract", "payment", "region",
          "support_calls", "hours_used_last_month", "days_since_last_payment", "left"]
rows = list(zip(customer_id, age_text, months, plan, monthly_fee, contract, payment_text, region,
           support_calls, hours_text, days_since_last_payment, np.where(left, "yes", "no")))

paths = [HERE / "customers.csv"]                 # the table goes next to this file
if (ROOT / "package.json").is_file():            # only inside the website project: it offers the file for download
    (SITE / "downloads").mkdir(exist_ok=True)
    paths.append(SITE / "downloads" / "customers.csv")
for path in paths:
    with open(path, "w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(header)
        writer.writerows(rows)

print(f"wrote {n} customers and {len(header)} columns to customers.csv")
print(f"customers who left: {left.sum()} of {n}")
