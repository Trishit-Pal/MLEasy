import copy

import torch
from sklearn.datasets import make_moons
from torch import nn

# ---- 1. The same noisy half moons: 80 points to train on, 80 held back ----
points, group = make_moons(n_samples=160, noise=0.3, random_state=7)
points = (1 + 8 * (points - points.min(axis=0)) / (points.max(axis=0) - points.min(axis=0))).round(3)

x = torch.tensor(points, dtype=torch.float32)
y = torch.tensor(group, dtype=torch.float32).reshape(-1, 1)
train_x, train_y, held_x, held_y = x[:80], y[:80], x[80:], y[80:]
mean, spread = train_x.mean(dim=0), train_x.std(dim=0)      # scale with numbers from the training points only
train_x, held_x = (train_x - mean) / spread, (held_x - mean) / spread

loss_function = nn.BCEWithLogitsLoss()


def train(dropout=0.0, weight_decay=0.0, batch_size=80, patience=None, epochs=1500, seed=0):
    """Trains the network of the playground. Returns the training loss, the validation loss and the passes made."""
    torch.manual_seed(seed)
    model = nn.Sequential(
        nn.Linear(2, 8), nn.Tanh(), nn.Dropout(dropout),      # dropout after each hidden layer
        nn.Linear(8, 8), nn.Tanh(), nn.Dropout(dropout),
        nn.Linear(8, 1),
    )
    optimizer = torch.optim.SGD(model.parameters(), lr=0.5, weight_decay=weight_decay)
    best_loss, best_weights, waited, passes = float("inf"), None, 0, 0

    for epoch in range(epochs):                               # one epoch = one pass over the training points
        passes = epoch + 1
        model.train()                                         # training mode: dropout is switched on
        order = torch.randperm(len(train_x))                  # shuffle, then go through the points in mini-batches
        for start in range(0, len(order), batch_size):
            batch = order[start:start + batch_size]
            loss = loss_function(model(train_x[batch]), train_y[batch])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

        model.eval()                                          # test mode: dropout is switched off
        with torch.no_grad():
            held_loss = loss_function(model(held_x), held_y).item()
        if held_loss < best_loss:                             # the best network so far: remember it
            best_loss, best_weights, waited = held_loss, copy.deepcopy(model.state_dict()), 0
        else:
            waited += 1
            if patience is not None and waited >= patience:   # early stopping: no progress for too long
                break

    if patience is not None:
        model.load_state_dict(best_weights)                   # go back to the best network
    model.eval()
    with torch.no_grad():
        return loss_function(model(train_x), train_y).item(), loss_function(model(held_x), held_y).item(), passes


# ---- 2. One trick at a time ----
results = {
    "no tricks": train(),
    "weight decay 0.005": train(weight_decay=0.005),
    "dropout 0.2": train(dropout=0.2),
    "mini-batches of 16": train(batch_size=16),
    "early stopping": train(patience=150),
    "all four together": train(weight_decay=0.005, dropout=0.2, batch_size=16, patience=150),
}
print("                       training loss   validation loss   passes over the data")
for name, (train_loss, held_loss, passes) in results.items():
    print(f"{name:20s}   {train_loss:13.3f}   {held_loss:15.3f}   {passes:20d}")
