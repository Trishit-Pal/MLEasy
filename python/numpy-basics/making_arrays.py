import numpy as np                      # everybody shortens the name to "np"

# From a Python list
a = np.array([1, 4, 2, 6, 3])
print("a           =", a)
print("type        =", type(a).__name__)      # an "ndarray": NumPy's array
print("how many    =", a.size)

# Ready-made arrays
print("zeros       =", np.zeros(4))                  # four zeros
print("ones        =", np.ones(3))                   # three ones
print("arange      =", np.arange(0, 10, 2))          # from 0 up to (not including) 10, in steps of 2
print("linspace    =", np.linspace(0, 1, 5))         # 5 numbers, evenly spread from 0 to 1

# A table: a list of rows
table = np.array([[1, 2, 3],
                  [4, 5, 6]])
print("table       =", table.tolist())
print("shape       =", table.shape)                  # (rows, columns)
