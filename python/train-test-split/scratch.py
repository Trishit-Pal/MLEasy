import numpy as np

# ---- 1. The data: hours studied and exam score for 30 students ----
rng = np.random.default_rng(0)
hours = rng.uniform(0.5, 5, size=30)
score = 10 + 8 * hours + rng.normal(0, 4, size=30)
n = len(hours)

def fit_line(x, y):
    """The best line through the points: returns the slope w and the intercept b."""
    w = np.sum((x - x.mean()) * (y - y.mean())) / np.sum((x - x.mean()) ** 2)
    b = y.mean() - w * x.mean()
    return w, b

def loss(w, b, x, y):
    return np.mean((w * x + b - y) ** 2)

# ---- 2. One split: 70% for training, 30% for testing ----
order = np.random.default_rng(42).permutation(n)   # the numbers 0 to 29 in a random order
test = order[:9]                                   # the first 9 of that order are kept for testing
train = order[9:]                                  # the other 21 are for training

w, b = fit_line(hours[train], score[train])        # fit on the training students ONLY
print("One split")
print(f"  training loss = {loss(w, b, hours[train], score[train]):6.2f}")
print(f"  test loss     = {loss(w, b, hours[test], score[test]):6.2f}")

# ---- 3. Five folds: every student is in the test group exactly once ----
folds = np.array_split(order, 5)                   # cut the random order into 5 groups of 6
fold_losses = []
print("Five folds")
for number, test in enumerate(folds, start=1):
    train = np.concatenate([fold for fold in folds if fold is not test])   # the other 4 groups
    w, b = fit_line(hours[train], score[train])
    fold_loss = loss(w, b, hours[test], score[test])
    fold_losses.append(fold_loss)
    print(f"  fold {number}: test loss = {fold_loss:6.2f}")

print(f"  average test loss = {np.mean(fold_losses):6.2f}")
