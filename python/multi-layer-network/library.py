import numpy as np
from sklearn.datasets import make_moons
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

# ---- 1. The two half moons of the playground (60 points) ----
points, group = make_moons(n_samples=60, noise=0.15, random_state=2)
points = (1 + 8 * (points - points.min(axis=0)) / (points.max(axis=0) - points.min(axis=0))).round(3)   # both inputs into 1..9


def network(hidden, start, activation="tanh"):
    """Scale the inputs, then a network with these hidden layers. `start` chooses the random starting weights."""
    return make_pipeline(
        StandardScaler(),
        MLPClassifier(hidden_layer_sizes=hidden, activation=activation, solver="lbfgs", max_iter=2000, random_state=start),
    )


# ---- 2. More hidden neurons can draw a more bent border. Five random starts for each size. ----
print("hidden layers   right on the 60 points, for five random starts")
scores = {}
for hidden in [(1,), (2,), (4,), (8, 8)]:
    scores[hidden] = [network(hidden, start).fit(points, group).score(points, group) for start in range(5)]
    print(f"{str(hidden):13s}   " + "  ".join(f"{score:4.0%}" for score in scores[hidden]))

# ---- 3. A look inside one network with 4 hidden neurons ----
model = network((4,), start=1).fit(points, group)
inside = model[-1]                                    # the last step of the pipeline is the network
print("\nshapes of the weight tables:", [table.shape for table in inside.coefs_])
print("numbers that were learned:", sum(table.size for table in inside.coefs_) + sum(b.size for b in inside.intercepts_))
print("answers for the first eight points:", model.predict(points[:8]))
print("their right answers:               ", group[:8])
print("chance of group 1 for the same points:", model.predict_proba(points[:8])[:, 1].round(2))

# ---- 4. Without an activation function, 8 + 8 neurons are no better than one line ----
plain_scores = [network((8, 8), start, activation="identity").fit(points, group).score(points, group) for start in range(5)]
print("\nno activation function, (8, 8):  " + "  ".join(f"{score:4.0%}" for score in plain_scores))
