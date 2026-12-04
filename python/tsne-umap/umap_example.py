import warnings
import numpy as np
import umap
from sklearn.datasets import load_digits
from sklearn.manifold import trustworthiness

# The same 150 digits as above: the first 25 pictures of each of the digits 0 to 5 (64 inputs each)
digits = load_digits()
rows = np.concatenate([np.where(digits.target == digit)[0][:25] for digit in range(6)])
pictures = digits.data[rows]

with warnings.catch_warnings():
    # random_state=0 gives the same picture every time, and turns off background threads
    warnings.simplefilter("ignore", UserWarning)
    model = umap.UMAP(
        n_components=2,        # a flat picture
        n_neighbors=15,        # how many neighbours every point looks at (the role of the perplexity in t-SNE)
        min_dist=0.1,          # how tightly points may be packed together in the picture
        random_state=0,
    )
    flat_umap = model.fit_transform(pictures)
    # Unlike t-SNE, a fitted UMAP model can place new rows in the same picture:
    new_places = model.transform(pictures[:3])

score = trustworthiness(pictures, flat_umap, n_neighbors=10)
print("the flat picture:", flat_umap.shape)
print(f"neighbour score of UMAP: {score:.3f}")
print("first 3 rows placed with transform():")
for i, (x, y) in enumerate(new_places):
    print(f"  row {i}: ({x:6.2f}, {y:6.2f})")
