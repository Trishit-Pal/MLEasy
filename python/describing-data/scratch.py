import numpy as np

# ---- 1. One list: minutes to get to school for 9 students ----
minutes = np.array([12, 14, 15, 16, 18, 18, 22, 25, 31])
n = len(minutes)


def quantile(values, q):
    """The value below which a share q of the values lies: a straight line between two neighbours."""
    s = np.sort(values)
    position = q * (len(s) - 1)               # the place in the sorted list, counted from 0
    below = int(np.floor(position))
    above = min(below + 1, len(s) - 1)
    return s[below] + (position - below) * (s[above] - s[below])


mean = minutes.sum() / n
median = quantile(minutes, 0.5)
values, counts = np.unique(minutes, return_counts=True)
modes = values[counts == counts.max()]          # the values that turn up most often
value_range = minutes.max() - minutes.min()

distances = minutes - mean                      # how far each value is from the mean
var_n = (distances ** 2).sum() / n              # divides by n: a whole population
var_n1 = (distances ** 2).sum() / (n - 1)       # divides by n - 1: a sample
sigma = np.sqrt(var_n)
s = np.sqrt(var_n1)
skewness = ((distances / sigma) ** 3).mean()    # the mean of the cubed z-scores

q1, q3 = quantile(minutes, 0.25), quantile(minutes, 0.75)
iqr = q3 - q1
p90 = quantile(minutes, 0.9)
print(f"mean {mean:.4f}, median {median}, modes {modes.tolist()}, range {value_range}")
print(f"variance: divided by n {var_n:.4f}, by n - 1 {var_n1:.4f}")
print(f"spread: sigma {sigma:.4f}, s {s:.4f}")
print(f"Q1 {q1}, Q3 {q3}, IQR {iqr}, 90th percentile {p90:.2f}")
print(f"skewness {skewness:.4f}")

# ---- 2. One far-away point: 60 minutes ----
far = np.append(minutes, 60)
far_q1, far_q3 = quantile(far, 0.25), quantile(far, 0.75)
far_iqr = far_q3 - far_q1
low_fence, high_fence = far_q1 - 1.5 * far_iqr, far_q3 + 1.5 * far_iqr
outside = far[(far < low_fence) | (far > high_fence)]
far_z = (far - far.mean()) / np.sqrt(((far - far.mean()) ** 2).sum() / (len(far) - 1))
print(f"with 60: mean {far.mean():.4f}, median {quantile(far, 0.5)}, Q1 {far_q1}, Q3 {far_q3}, IQR {far_iqr}")
print(f"fences {low_fence} and {high_fence}, outside: {outside.tolist()}, z-score of 60: {far_z[-1]:.4f}")

# ---- 3. Why the sample divides by n - 1: every sample of 2 from the population {0, 2} ----
population = np.array([0, 2])
true_variance = ((population - population.mean()) ** 2).mean()           # 1
samples = [np.array([a, b]) for a in population for b in population]       # 4 samples, all equally likely
by_n = np.mean([((x - x.mean()) ** 2).sum() / 2 for x in samples])
by_n1 = np.mean([((x - x.mean()) ** 2).sum() / 1 for x in samples])
print(f"true variance {true_variance}, average over the samples: divided by n {by_n}, by n - 1 {by_n1}")

# ---- 4. Skewness of a list with a long tail to the right, a balanced one and a mirrored one ----
def skew(values):
    d = values - values.mean()
    return ((d / np.sqrt((d ** 2).mean())) ** 3).mean()


balanced = np.array([10, 15, 20, 25, 30])
mirrored = 42 - minutes                         # the long tail is now on the left
print(f"skewness: right tail {skew(minutes):.4f}, balanced {skew(balanced):.4f}, left tail {skew(mirrored):.4f}")

# ---- 5. Two lists: hours studied and exam score of 5 students ----
hours = np.array([1, 2, 3, 4, 5])
score = np.array([50, 70, 80, 70, 80])
dx, dy = hours - hours.mean(), score - score.mean()
cov = (dx * dy).sum() / (len(hours) - 1)       # divides by n - 1
s_hours = np.sqrt((dx ** 2).sum() / (len(hours) - 1))
s_score = np.sqrt((dy ** 2).sum() / (len(hours) - 1))
r = cov / (s_hours * s_score)                   # covariance on a common scale
print(f"covariance {cov}, spreads {s_hours:.4f} and {s_score:.4f}, correlation {r:.4f}")
