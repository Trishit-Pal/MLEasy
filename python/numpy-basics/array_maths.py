import numpy as np

a = np.array([1, 4, 2, 6, 3])
b = np.array([2, 1, 5, 2, 4])

# ---- The plain Python way: a loop ----
total = []
for i in range(len(a)):
    total.append(int(a[i] + b[i]))
print("with a loop =", total)

# ---- The NumPy way: no loop ----
print("a + b       =", a + b)          # add the matching numbers
print("a * b       =", a * b)          # multiply the matching numbers
print("a * 2       =", a * 2)          # the single number 2 is used for every position
print("a ** 2      =", a ** 2)         # square every number
print("a @ b       =", a @ b)          # the dot product: one number

# ---- Summaries ----
print("sum         =", a.sum())
print("mean        =", a.mean())
print("max         =", a.max(), "at position", a.argmax())

# ---- Questions and filters ----
print("a > 3       =", a > 3)          # True or False for every number
print("a[a > 3]    =", a[a > 3])       # keep only the numbers where the answer is True
print("how many > 3:", (a > 3).sum())  # True counts as 1 and False as 0

loop_result, numpy_result = total, (a + b).tolist()
