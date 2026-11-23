import warnings

import numpy as np
from sklearn.datasets import make_moons
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import log_loss
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore", category=ConvergenceWarning)   # some runs below are stopped on purpose

# ---- 1. The noisy half moons of the playground: 80 points to train on, 80 held back ----
points, group = make_moons(n_samples=160, noise=0.3, random_state=7)
points = (1 + 8 * (points - points.min(axis=0)) / (points.max(axis=0) - points.min(axis=0))).round(3)
train_x, train_y = points[:80], group[:80]
held_x, held_y = points[80:], group[80:]


def both_losses(model):
    """The loss on the training points and on the held-back points."""
    return log_loss(train_y, model.predict_proba(train_x)), log_loss(held_y, model.predict_proba(held_x))


def network(**settings):
    return make_pipeline(StandardScaler(), MLPClassifier(hidden_layer_sizes=(8, 8), activation="tanh", random_state=0, **settings))


# ---- 2. Weight decay: in scikit-learn it is called alpha ----
print("weight decay (alpha)   training loss   validation loss   validation right")
decay_results = {}
for alpha in [0.0, 0.01, 0.1, 1.0, 10.0]:
    model = network(solver="lbfgs", alpha=alpha, max_iter=5000).fit(train_x, train_y)
    decay_results[alpha] = both_losses(model)
    print(f"{alpha:20.2f}   {decay_results[alpha][0]:13.3f}   {decay_results[alpha][1]:15.3f}   {model.score(held_x, held_y):16.0%}")

# ---- 3. Early stopping: scikit-learn holds back a part of the training points by itself ----
# (solver="adam" trains in mini-batches; batch_size=16 gives five steps for each pass over the 80 points)
patient = network(solver="adam", batch_size=16, learning_rate_init=0.01, max_iter=3000, alpha=0.0, tol=0.0, n_iter_no_change=3000).fit(train_x, train_y)
early = network(
    solver="adam", batch_size=16, learning_rate_init=0.01, max_iter=3000, alpha=0.0,
    early_stopping=True,           # hold back a part of the training points and watch the score on them
    validation_fraction=0.25,      # a quarter of the 80 points
    n_iter_no_change=30,           # the patience: stop after 30 passes without a better score
).fit(train_x, train_y)
patient_losses, early_losses = both_losses(patient), both_losses(early)
print("\n                     passes over the data   training loss   validation loss")
print(f"no early stopping    {patient[-1].n_iter_:20d}   {patient_losses[0]:13.3f}   {patient_losses[1]:15.3f}")
print(f"early stopping       {early[-1].n_iter_:20d}   {early_losses[0]:13.3f}   {early_losses[1]:15.3f}")
