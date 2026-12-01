import numpy as np

# ---- 1. Fair die and half-loaded die: PMF, CDF, E[X], Var(X) and aX + b ----
faces = np.array([1, 2, 3, 4, 5, 6])
fair_p = np.full(6, 1 / 6)
load = 0.5
loaded_p = np.array([(1 - load) / 6, 1 / 6, 1 / 6, 1 / 6, 1 / 6, (1 + load) / 6])

fair_cdf = np.cumsum(fair_p)
fair_mean = float(np.dot(faces, fair_p))
fair_var = float(np.dot((faces - fair_mean) ** 2, fair_p))

loaded_cdf = np.cumsum(loaded_p)
loaded_mean = float(np.dot(faces, loaded_p))
loaded_ex2 = float(np.dot(faces ** 2, loaded_p))
loaded_var = loaded_ex2 - loaded_mean ** 2    # shortcut: E[X^2] - (E[X])^2
loaded_sigma = float(np.sqrt(loaded_var))

# Linear rescaling Y = 2X + 3 on the half-loaded die
y_faces = 2 * faces + 3
y_mean = float(np.dot(y_faces, loaded_p))
y_var = float(np.dot((y_faces - y_mean) ** 2, loaded_p))

print(f"fair die: E[X] = {fair_mean:.4f}, Var(X) = {fair_var:.4f}, F(3) = {fair_cdf[2]:.4f}")
print(f"loaded die (0.5): E[X] = {loaded_mean:.4f}, Var(X) = {loaded_var:.4f}, sigma = {loaded_sigma:.4f}")
print(f"rescaled Y = 2X + 3: E[Y] = {y_mean:.4f}, Var(Y) = {y_var:.4f}")

# ---- 2. Flat continuous density: chance is area ----
wait_height = 1 / 10                          # bus wait on [0, 10] minutes
wait_area = (5 - 2) * wait_height             # P(2 <= W <= 5)
narrow_height = 1 / 0.5                       # uniform on [0, 0.5]: height is 2, above 1
narrow_area = (0.4 - 0.1) * narrow_height     # P(0.1 <= U <= 0.4)
print(f"flat [0, 10]: height {wait_height:.2f}, P(2 <= W <= 5) = {wait_area:.2f}")
print(f"flat [0, 0.5]: height {narrow_height:.2f}, P(0.1 <= U <= 0.4) = {narrow_area:.2f}")

# ---- 3. Two variables together: 20 families, X = cars, Y = children ----
cars = np.array([1, 2])
children = np.array([0, 1, 2])
counts = np.array([[3, 6, 1], [1, 4, 5]])
joint = counts / counts.sum()

px = joint.sum(axis=1)                        # marginal of X: add across each row
py = joint.sum(axis=0)                        # marginal of Y: add down each column
given_x1 = joint[0] / px[0]                   # conditional chances when X = 1 car
given_x2 = joint[1] / px[1]                   # conditional chances when X = 2 cars
cond_mean_x1 = float(np.dot(children, given_x1))
cond_mean_x2 = float(np.dot(children, given_x2))

independent_table = np.outer(px, py)
is_independent = bool(np.allclose(joint, independent_table))

mx = float(np.dot(cars, px))
my = float(np.dot(children, py))
var_x = float(np.dot((cars - mx) ** 2, px))
var_y = float(np.dot((children - my) ** 2, py))
exy = float((cars[:, None] * children[None, :] * joint).sum())
cov_xy = exy - mx * my
rho_xy = cov_xy / float(np.sqrt(var_x) * np.sqrt(var_y))
var_sum = float((((cars[:, None] + children[None, :]) - (mx + my)) ** 2 * joint).sum())

# Zero-covariance counterexample: Cov = 0, yet not independent
zero_cov_counts = np.array([[1, 8, 1], [4, 2, 4]])
zc_joint = zero_cov_counts / zero_cov_counts.sum()
zc_px, zc_py = zc_joint.sum(axis=1), zc_joint.sum(axis=0)
zc_cov = float(((cars - np.dot(cars, zc_px))[:, None] * (children - np.dot(children, zc_py))[None, :] * zc_joint).sum())
zc_independent = bool(np.allclose(zc_joint, np.outer(zc_px, zc_py)))

print(f"marginals: p_X = {np.round(px, 4).tolist()}, p_Y = {np.round(py, 4).tolist()}")
print(f"given X = 1: {given_x1.round(2).tolist()}, E[Y | X = 1] = {cond_mean_x1:.2f}")
print(f"given X = 2: {given_x2.round(2).tolist()}, E[Y | X = 2] = {cond_mean_x2:.2f}")
print(f"independent: {is_independent}, Cov(X, Y) = {cov_xy:.2f}, rho = {rho_xy:.4f}, Var(X + Y) = {var_sum:.2f}")
print(f"zero-covariance table: Cov = {zc_cov:.2f}, independent = {zc_independent}")
