import numpy as np

# ---- Vectors ----
a = np.array([3, 1])
b = np.array([1, 2.5])

print("a + b      =", a + b)                    # NumPy adds the matching numbers by itself
print("a . b      =", a @ b)                    # the sign @ is the dot product
print("length of a =", round(np.linalg.norm(a), 4))

# ---- Matrix times vector ----
X = np.array([[1, 2],
              [3, 4],
              [5, 6]])
w = np.array([10, 1])

print("shape of X =", X.shape)                  # (rows, columns)
print("X times w  =", X @ w)

# ---- Matrix times matrix ----
A = np.array([[1, 2], [3, 4]])
B = np.array([[5, 6], [7, 8]])

print("A times B  =", (A @ B).tolist())
print("B times A  =", (B @ A).tolist())
print("X turned   =", X.T.tolist())             # .T is the transpose
