import torch

def walk(**settings):
    w = torch.tensor([-4.5, 1.5], dtype=torch.float64, requires_grad=True)
    optimizer = torch.optim.SGD([w], lr=0.01, **settings)    # the extra settings switch momentum on
    for step in range(100):
        loss = 0.5 * w[0] ** 2 + 10 * w[1] ** 2
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    return w.detach(), (0.5 * w[0] ** 2 + 10 * w[1] ** 2).item()

w_plain, loss_plain = walk()                                   # plain gradient descent
w_momentum, loss_momentum = walk(momentum=0.9)                 # with momentum
w_nesterov, loss_nesterov = walk(momentum=0.9, nesterov=True)  # with Nesterov momentum

print(f"loss after 100 steps, plain:    {loss_plain:8.4f}")
print(f"loss after 100 steps, momentum: {loss_momentum:8.4f}")
print(f"loss after 100 steps, nesterov: {loss_nesterov:8.4f}")
