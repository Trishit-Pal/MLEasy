import torch

# ---- 1. The example of the lesson. requires_grad=True tells PyTorch to keep track of these numbers. ----
x = torch.tensor([2.0, 1.0])
answer = torch.tensor(1.0)
W1 = torch.tensor([[1.0, -1.0], [0.5, 0.5]], requires_grad=True)
b1 = torch.tensor([0.0, -1.0], requires_grad=True)
W2 = torch.tensor([1.0, -2.0], requires_grad=True)
b2 = torch.tensor(0.5, requires_grad=True)


def loss_of():
    a1 = torch.relu(W1 @ x + b1)                  # hidden layer
    chance = torch.sigmoid(W2 @ a1 + b2)          # output neuron
    return -torch.log(chance) if answer == 1 else -torch.log(1 - chance)


# ---- 2. Forward pass, then one call does the whole backward pass ----
loss = loss_of()
loss.backward()                                   # backpropagation
print("loss:", round(loss.item(), 4))
print("gradients of W1:", W1.grad)
print("gradients of b1:", b1.grad)
print("gradients of W2:", W2.grad)
print("gradient of b2: ", b2.grad)

# ---- 3. The update, written by hand ----
with torch.no_grad():                             # the update itself must not be tracked
    for number in (W1, b1, W2, b2):
        number -= 0.1 * number.grad               # move against the gradient
new_loss = loss_of()
print("loss after one step:", round(new_loss.item(), 4))
