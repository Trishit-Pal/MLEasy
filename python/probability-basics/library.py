import numpy as np
from scipy.stats import norm

# ---- Average and spread ----
values = np.array([2, 4, 4, 4, 5, 5, 7, 9])
mean = np.mean(values)
spread = np.std(values)
print(f"mean = {mean}, spread = {spread}")

# ---- The bell curve ----
heights = norm(loc=165, scale=7)             # a bell curve with mean 165 and spread 7

height_170 = heights.pdf(170)                # pdf: the height of the curve at a value
print(f"Height of the curve at 170: {height_170:.5f}")

# cdf(x) is the chance of a value below x. A difference of two gives the chance of a value in between.
within_one = heights.cdf(172) - heights.cdf(158)
within_two = heights.cdf(179) - heights.cdf(151)
within_three = heights.cdf(186) - heights.cdf(144)
print(f"Chance of a height within 1 spread of the mean:  {within_one:.4f}")
print(f"Chance of a height within 2 spreads of the mean: {within_two:.4f}")
print(f"Chance of a height within 3 spreads of the mean: {within_three:.4f}")
print(f"Chance of a height above 180: {1 - heights.cdf(180):.4f}")
