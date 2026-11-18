# Vectors and matrices with plain Python lists and loops, so that nothing is hidden.

# ---- 1. Vectors: lists of numbers ----
a = [3, 1]
b = [1, 2.5]

def add(u, v):
    return [u[i] + v[i] for i in range(len(u))]            # add the matching numbers

def dot(u, v):
    total = 0
    for i in range(len(u)):
        total = total + u[i] * v[i]                        # multiply the matching numbers, and add up
    return total

def length(u):
    return dot(u, u) ** 0.5                                # square root of the sum of the squares

print("a + b      =", add(a, b))
print("a . b      =", dot(a, b))
print("length of a =", round(length(a), 4))

# ---- 2. A matrix: a table of numbers, written as a list of rows ----
X = [[1, 2],
     [3, 4],
     [5, 6]]          # 3 rows and 2 columns: for example 3 students with 2 inputs each
w = [10, 1]           # one weight for each column

def matrix_times_vector(M, v):
    return [dot(row, v) for row in M]                      # one dot product for each row

print("X times w  =", matrix_times_vector(X, w))

# ---- 3. Matrix times matrix ----
A = [[1, 2],
     [3, 4]]
B = [[5, 6],
     [7, 8]]

def matrix_times_matrix(M, N):
    rows, columns = len(M), len(N[0])
    result = [[0] * columns for _ in range(rows)]
    for i in range(rows):
        for j in range(columns):
            column_j = [N[k][j] for k in range(len(N))]    # column j of the second matrix
            result[i][j] = dot(M[i], column_j)             # row i of the first, dot column j of the second
    return result

def transpose(M):
    return [[M[i][j] for i in range(len(M))] for j in range(len(M[0]))]   # rows become columns

print("A times B  =", matrix_times_matrix(A, B))
print("B times A  =", matrix_times_matrix(B, A))
print("X turned   =", transpose(X))
