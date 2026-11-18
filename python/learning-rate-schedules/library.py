import torch
from torch.optim import lr_scheduler

def walk(make_scheduler):
    w = torch.tensor([-4.5, 1.5], dtype=torch.float64, requires_grad=True)
    optimizer = torch.optim.SGD([w], lr=0.1)
    scheduler = make_scheduler(optimizer)        # the scheduler changes the optimizer's learning rate
    for step in range(100):
        loss = 0.5 * w[0] ** 2 + 10 * w[1] ** 2
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()                         # one step with the current learning rate
        scheduler.step()                         # then set the learning rate for the next step
    return w.detach(), (0.5 * w[0] ** 2 + 10 * w[1] ** 2).item()

final = {
    "step": walk(lambda opt: lr_scheduler.StepLR(opt, step_size=25, gamma=0.5)),
    "exponential": walk(lambda opt: lr_scheduler.ExponentialLR(opt, gamma=0.01 ** (1 / 100))),
    "cosine": walk(lambda opt: lr_scheduler.CosineAnnealingLR(opt, T_max=100)),
}

for name, (w, loss) in final.items():
    print(f"{name:12s} loss after 100 steps: {loss:.4f}")
