import torch

w = torch.tensor([-4.5, 1.5], dtype=torch.float64, requires_grad=True)

optimizer = torch.optim.Adam([w], lr=0.1)       # beta1 = 0.9 and beta2 = 0.999 are already the defaults

for t in range(1, 101):
    loss = 0.5 * w[0] ** 2 + 10 * w[1] ** 2
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

    if t in (1, 2, 10, 50, 100):
        new_loss = 0.5 * w[0] ** 2 + 10 * w[1] ** 2
        print(f"step {t:3d}   w1 = {w[0].item():7.4f}   w2 = {w[1].item():7.4f}   loss = {new_loss.item():8.4f}")
