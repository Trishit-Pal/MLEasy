import torch

def walk(make_optimizer):
    w = torch.tensor([-4.5, 1.5], dtype=torch.float64, requires_grad=True)
    optimizer = make_optimizer([w])
    for step in range(100):
        loss = 0.5 * w[0] ** 2 + 10 * w[1] ** 2
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    return w.detach(), (0.5 * w[0] ** 2 + 10 * w[1] ** 2).item()

w_adagrad, loss_adagrad = walk(lambda params: torch.optim.Adagrad(params, lr=0.1))
w_rmsprop, loss_rmsprop = walk(lambda params: torch.optim.RMSprop(params, lr=0.1, alpha=0.9))   # alpha is the decay

print(f"loss after 100 steps, AdaGrad: {loss_adagrad:.4f}")
print(f"loss after 100 steps, RMSProp: {loss_rmsprop:.4f}")
