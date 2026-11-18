import numpy as np

a = np.array([10, 20, 30, 40, 50])

# ---- Picking from an array (counting starts at 0) ----
print("first       =", a[0])
print("last        =", a[-1])                # a minus sign counts from the end
print("a[1:4]      =", a[1:4])               # positions 1, 2 and 3 (the end is not included)
print("first three =", a[:3])

# ---- A table: 3 students (rows) and 2 inputs (columns) ----
X = np.array([[1, 2],
              [3, 4],
              [5, 6]])
print("shape       =", X.shape)
print("row 0       =", X[0])                 # the first student
print("column 1    =", X[:, 1])              # the second input of every student (":" means "all rows")
print("one number  =", X[2, 0])              # row 2, column 0

# ---- Summaries along one direction ----
print("mean of each column =", X.mean(axis=0))   # axis=0: go down the rows, one result for each column
print("mean of each row    =", X.mean(axis=1))   # axis=1: go along the columns, one result for each row

# ---- Changing the shape ----
flat = np.arange(6)
print("flat        =", flat)
print("as 2 rows   =", flat.reshape(2, 3).tolist())
print("as 1 column =", flat.reshape(-1, 1).tolist())   # -1 means "work this number out for me"
