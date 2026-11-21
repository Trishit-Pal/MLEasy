import numpy as np
from sklearn.datasets import load_digits
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

np.set_printoptions(suppress=True)                    # print small numbers as 0.0007, not as 7e-04

# ---- 1. Three inputs that lie close to a flat sheet (the 3D picture of the lesson) ----
rng = np.random.default_rng(21)
along = rng.normal(0, 2.2, size=80)                   # most of the spread: one direction on the sheet
across = rng.normal(0, 1.0, size=80)                  # less spread: the second direction on the sheet
off = rng.normal(0, 0.25, size=80)                    # very little spread: away from the sheet
first = np.array([0.7, 0.6, 0.39])
second = np.array([-0.5, 0.75, -0.26])
third = np.cross(first, second)
cloud = 5 + np.outer(along, first / np.linalg.norm(first)) + np.outer(across, second / np.linalg.norm(second)) + np.outer(off, third / np.linalg.norm(third))
cloud = cloud.round(3)

model = PCA(n_components=2)                           # keep two directions
flat = model.fit_transform(cloud)                     # every row as two numbers
rebuilt = model.inverse_transform(flat)               # and back to three numbers

print("shares of the spread along the two kept directions:", model.explained_variance_ratio_.round(3))
print("together:", model.explained_variance_ratio_.sum().round(3))
print("first row:", cloud[0], " -> two numbers:", flat[0].round(3), " -> rebuilt:", rebuilt[0].round(2))
print("mean squared distance between the rows and their rebuilt copies:", np.mean(np.sum((cloud - rebuilt) ** 2, axis=1)).round(4))

# ---- 2. Real data with many inputs: 1,797 small pictures of hand-written digits, 64 numbers each ----
digits = load_digits().data
print("\nthe digits table:", digits.shape)

two = PCA(n_components=2).fit(digits)
print("share of the spread kept by 2 directions:", two.explained_variance_ratio_.sum().round(3))

enough = PCA(n_components=0.90).fit(digits)           # as many directions as are needed to keep 90% of the spread
print("directions needed to keep 90% of the spread:", enough.n_components_, "of 64")

# ---- 3. Scale first: age in years and income in dollars ----
rng = np.random.default_rng(3)
age = rng.normal(40, 12, size=200)
income = 20000 + 900 * age + rng.normal(0, 9000, size=200)     # income rises with age
people = np.column_stack([age, income])

raw = PCA().fit(people)
scaled = PCA().fit(StandardScaler().fit_transform(people))
print("\nfirst direction, raw numbers   :", raw.components_[0].round(4), "  share:", raw.explained_variance_ratio_[0].round(4))
print("first direction, scaled numbers:", scaled.components_[0].round(4), "  share:", scaled.explained_variance_ratio_[0].round(4))
