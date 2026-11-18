import torch

# ---- Part 1: the slope of y = x^2 at x = 3 ----
x = torch.tensor(3.0, dtype=torch.float64, requires_grad=True)   # requires_grad: "please keep track of this number"
y = x ** 2
y.backward()                      # work out the slope of y with respect to x
slope_at_3 = x.grad.item()
print(f"Slope of y = x^2 at x = 3: {slope_at_3:.4f}")

# ---- Part 2: the gradient of w1^2 + 3 * w2^2 at the point (1, 2) ----
w = torch.tensor([1.0, 2.0], dtype=torch.float64, requires_grad=True)
height = w[0] ** 2 + 3 * w[1] ** 2
height.backward()                 # one slope for each input, all at once
grad = w.grad
print(f"Gradient at (1, 2): ({grad[0].item():.4f}, {grad[1].item():.4f})")
