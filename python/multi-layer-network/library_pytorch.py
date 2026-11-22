import torch
from sklearn.datasets import make_moons
from torch import nn

# ---- 1. The same two half moons, as tensors (the tables of PyTorch) ----
points, group = make_moons(n_samples=60, noise=0.15, random_state=2)
points = (1 + 8 * (points - points.min(axis=0)) / (points.max(axis=0) - points.min(axis=0))).round(3)

x = torch.tensor(points, dtype=torch.float32)
x = (x - x.mean(dim=0)) / x.std(dim=0)                  # scale the inputs: mean 0, spread 1
y = torch.tensor(group, dtype=torch.float32).reshape(-1, 1)

# ---- 2. The network: 2 inputs -> 4 hidden neurons with tanh -> 1 output ----
torch.manual_seed(0)                                    # the same random starting weights every time
model = nn.Sequential(
    nn.Linear(2, 4),                                    # a layer: weights and biases of 4 neurons
    nn.Tanh(),                                          # their activation function
    nn.Linear(4, 1),                                    # the output neuron (it gives the sum z, not yet the chance)
)
loss_function = nn.BCEWithLogitsLoss()                  # the sigmoid and the log loss in one step
optimizer = torch.optim.SGD(model.parameters(), lr=1.0)   # plain gradient descent

# ---- 3. Training: the same four lines in every step ----
losses = []
for number in range(1001):
    loss = loss_function(model(x), y)                   # forward pass and loss
    losses.append(loss.item())
    if number % 200 == 0:
        print(f"step {number:4d}: loss {loss.item():.3f}")
    optimizer.zero_grad()                               # forget the old gradients
    loss.backward()                                     # backward pass: PyTorch works out every gradient
    optimizer.step()                                    # one step of gradient descent

# ---- 4. Use the trained network ----
with torch.no_grad():                                   # no gradients are needed for predictions
    chances = torch.sigmoid(model(x))
accuracy = ((chances >= 0.5).float() == y).float().mean().item()
print(f"right on the 60 points: {accuracy:.0%}")
print("numbers that were learned:", sum(p.numel() for p in model.parameters()))
