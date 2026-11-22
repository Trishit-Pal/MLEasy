import numpy as np
from sklearn.datasets import make_blobs      # only used to make the data

# ---- 1. The data: 150 rows with 8 inputs, made as three groups (one of the data sets of the playground) ----
table, made_as = make_blobs(n_samples=150, n_features=8, centers=3, cluster_std=2.0, random_state=31)
table = table.round(2)
n = len(table)


def neighbour_shares(table, perplexity):
    """For every row i: a share for every other row j, which says how much j counts as a neighbour of i."""
    difference = table[:, None, :] - table[None, :, :]
    squared = np.sum(difference ** 2, axis=2)                # squared distance between every two rows
    shares = np.zeros((n, n))
    for i in range(n):
        low, high, narrowness = 0.0, np.inf, 1.0             # search the width of the bell around row i
        for _ in range(60):
            row = np.exp(-squared[i] * narrowness)
            row[i] = 0                                       # a row is not its own neighbour
            row = row / row.sum()
            # the entropy says over how many rows the shares are spread: exp(entropy) is that number of neighbours
            entropy = -np.sum(row[row > 0] * np.log(row[row > 0]))
            if abs(entropy - np.log(perplexity)) < 1e-6:
                break
            if entropy > np.log(perplexity):                 # too many neighbours: make the bell narrower
                low, narrowness = narrowness, (narrowness * 2 if high == np.inf else (narrowness + high) / 2)
            else:                                            # too few neighbours: make the bell wider
                high, narrowness = narrowness, (narrowness + low) / 2
        shares[i] = row
    return (shares + shares.T) / (2 * n)                     # the same in both directions; everything adds up to 1


def t_sne(table, perplexity=30, iterations=500, seed=1, show=()):
    p = neighbour_shares(table, perplexity)
    rng = np.random.default_rng(seed)
    picture = rng.normal(0, 1e-4, size=(n, 2))               # the start: a tiny random dot
    speed = np.zeros((n, 2))
    for number in range(1, iterations + 1):
        difference = picture[:, None, :] - picture[None, :, :]
        closeness = 1 / (1 + np.sum(difference ** 2, axis=2))    # how close two points are in the picture
        np.fill_diagonal(closeness, 0)
        q = closeness / closeness.sum()                          # the same kind of shares, but for the picture

        pull = 4 if number <= 100 else 1                         # at first, neighbours pull extra strongly
        force = (pull * p - q) * closeness                       # positive: pull together; negative: push apart
        gradient = 4 * np.sum(force[:, :, None] * difference, axis=1)

        speed = (0.5 if number <= 100 else 0.8) * speed - 100 * gradient    # a step with momentum
        picture = picture + speed
        picture = picture - picture.mean(axis=0)                 # keep the picture centred

        if number in show:
            cost = np.sum(p[p > 0] * np.log(p[p > 0] / np.maximum(q[p > 0], 1e-12)))
            print(f"  iteration {number:3d}: cost {cost:.3f}")
    return picture


print("t-SNE on 150 rows with 8 inputs")
picture = t_sne(table, show=(1, 100, 250, 500))

# ---- 2. Did the three groups stay together? Look at the closest neighbour of every point in the picture ----
difference = picture[:, None, :] - picture[None, :, :]
distance = np.sum(difference ** 2, axis=2)
np.fill_diagonal(distance, np.inf)
closest = distance.argmin(axis=1)
same_group = np.mean(made_as[closest] == made_as)
print(f"points whose closest neighbour in the picture is from the same group: {same_group:.0%}")
