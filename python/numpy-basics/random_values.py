import numpy as np

rng = np.random.default_rng(0)       # a random number maker. The seed 0 gives the same numbers on every run.

print("3 numbers between 0 and 1   =", rng.random(3).round(3))
print("5 whole numbers from 1 to 6 =", rng.integers(1, 7, size=5))            # like throwing a die 5 times
print("4 numbers from a bell curve =", rng.normal(165, 7, size=4).round(1))   # mean 165, spread 7
print("a shuffled order of 0 to 5  =", rng.permutation(6))

again = np.random.default_rng(0)     # the same seed again
print("same seed, same numbers     =", again.random(3).round(3))
