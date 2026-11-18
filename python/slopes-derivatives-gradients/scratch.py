import numpy as np

# ================= Part 1: the slope of a curve at one point =================
def f(x):
    return x ** 2                        # the curve y = x squared

x = 3.0
print("Slope of y = x^2 at x = 3, from two points that move closer together")
for gap in (1, 0.1, 0.01, 0.001):
    rise = f(x + gap) - f(x)             # how much y changes between the two points
    slope = rise / gap                   # rise divided by run
    print(f"  gap = {gap:<6}  slope = {slope:.4f}")
print("  the rule for this curve says: slope = 2 * x =", 2 * x)

def derivative(function, x, gap=1e-6):
    """The slope of any curve at x: use a point a little to the left and one a little to the right."""
    return (function(x + gap) - function(x - gap)) / (2 * gap)

slope_at_3 = derivative(f, 3.0)
print(f"  our derivative function gives: {slope_at_3:.4f}")

# ================= Part 2: the gradient of a surface at one point =================
def height(w):
    return w[0] ** 2 + 3 * w[1] ** 2     # a surface with two inputs: w1 squared plus 3 times w2 squared

def gradient(function, w, gap=1e-6):
    """One slope for each input: change only that input a little, and keep the others still."""
    slopes = np.zeros(len(w))
    for i in range(len(w)):
        step = np.zeros(len(w))
        step[i] = gap                    # a tiny step in direction i only
        slopes[i] = (function(w + step) - function(w - step)) / (2 * gap)
    return slopes

w = np.array([1.0, 2.0])
grad = gradient(height, w)
print("Gradient of w1^2 + 3 * w2^2 at the point (1, 2)")
print(f"  from tiny steps:  ({grad[0]:.4f}, {grad[1]:.4f})")
print(f"  from the rules:   ({2 * w[0]:.4f}, {6 * w[1]:.4f})")

# One step against the gradient makes the height smaller
new_w = w - 0.1 * grad
print(f"  height at (1, 2) = {height(w):.2f}; after one step downhill = {height(new_w):.2f}")
