import numpy as np
from sklearn.datasets import load_digits
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE, trustworthiness

# ---- 1. The digits of the playground: the first 25 pictures of each of the digits 0 to 5. 64 inputs each ----
digits = load_digits()
rows = np.concatenate([np.where(digits.target == digit)[0][:25] for digit in range(6)])
pictures, digit_of = digits.data[rows], digits.target[rows]
print("the table:", pictures.shape)

# ---- 2. A flat picture with PCA, and one with t-SNE ----
flat_pca = PCA(n_components=2).fit_transform(pictures)
model = TSNE(n_components=2, perplexity=30, random_state=0)
flat_tsne = model.fit_transform(pictures)

# trustworthiness: a score from 0 to 1. Are the 10 closest points of every row in the picture also close to it
# in the data? 1 = yes, for every row. Random places give about 0.5.
print(f"neighbour score of PCA  : {trustworthiness(pictures, flat_pca, n_neighbors=10):.3f}")
print(f"neighbour score of t-SNE: {trustworthiness(pictures, flat_tsne, n_neighbors=10):.3f}")

# ---- 3. The perplexity: how many neighbours every point looks at ----
print("\nperplexity   neighbour score")
kept = {}
for perplexity in (2, 5, 30, 45):
    flat = TSNE(n_components=2, perplexity=perplexity, random_state=0).fit_transform(pictures)
    kept[perplexity] = trustworthiness(pictures, flat, n_neighbors=10)
    print(f"{perplexity:10d}   {kept[perplexity]:.3f}")

# ---- 4. Another random start gives another picture: where does the first row land? ----
# (by default scikit-learn starts from the PCA picture, which gives the same result every time; init="random" does not)
places = [TSNE(n_components=2, perplexity=30, init="random", random_state=seed).fit_transform(pictures)[0] for seed in (0, 1, 2)]
print("\nthe place of the first row for three random starts:")
for seed, place in enumerate(places):
    print(f"  start {seed}: ({place[0]:6.1f}, {place[1]:6.1f})")
