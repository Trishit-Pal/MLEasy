import torch

# The same start as before. requires_grad=True asks PyTorch to work out the gradient for us.
w = torch.tensor([-4.5, 1.5], dtype=torch.float64, requires_grad=True)

optimizer = torch.optim.SGD([w], lr=0.04)       # SGD with these settings is plain gradient descent

for step in range(1, 101):
    loss = 0.5 * w[0] ** 2 + 10 * w[1] ** 2     # the same long narrow valley
    optimizer.zero_grad()                       # forget the gradient of the step before
    loss.backward()                             # PyTorch works out the gradient (no formula from us)
    optimizer.step()                            # w = w - learning_rate * gradient

    if step in (1, 2, 10, 50, 100):
        new_loss = 0.5 * w[0] ** 2 + 10 * w[1] ** 2
        print(f"step {step:3d}   w1 = {w[0].item():7.4f}   w2 = {w[1].item():7.4f}   loss = {new_loss.item():8.4f}")
