import numpy as np

rng = np.random.default_rng(0)          # gives the same "random" numbers every time

# ---- 1. A chance is a long-run share: throw a coin many times ----
throws = rng.integers(0, 2, size=10000)          # 10,000 throws: 0 = tails, 1 = heads
print("Share of heads after n throws")
for n in (10, 100, 1000, 10000):
    print(f"  n = {n:5d}   share = {throws[:n].mean():.4f}")

# ---- 2. Average and spread, step by step ----
values = np.array([2, 4, 4, 4, 5, 5, 7, 9])
mean = values.sum() / len(values)                             # add everything, divide by how many
distances = values - mean                                     # how far each value is from the mean
spread = np.sqrt((distances ** 2).sum() / len(values))        # square, average, square root
print(f"Values {values.tolist()}: mean = {mean}, spread = {spread}")

# ---- 3. The bell curve: how common a value is ----
def bell(x, mean, spread):
    return np.exp(-0.5 * ((x - mean) / spread) ** 2) / (spread * np.sqrt(2 * np.pi))

height_170 = bell(170, 165, 7)
print(f"Height of the bell curve (mean 165, spread 7) at 170: {height_170:.5f}")

# ---- 4. Check the "68% rule" with 100,000 random heights ----
heights = rng.normal(165, 7, size=100000)                     # heights in cm: mean 165, spread 7
within_one = np.mean((heights >= 158) & (heights <= 172))     # share between mean - spread and mean + spread
within_two = np.mean((heights >= 151) & (heights <= 179))
print(f"Share of heights within 1 spread of the mean: {within_one:.3f}")
print(f"Share of heights within 2 spreads of the mean: {within_two:.3f}")

# ---- 5. A chance that depends on something we know ----
spam_with_free, spam_total = 24, 30          # 30 spam emails, 24 of them contain the word "free"
ham_with_free, ham_total = 7, 70             # 70 normal emails, 7 of them contain the word "free"
chance_spam = spam_total / (spam_total + ham_total)
chance_spam_given_free = spam_with_free / (spam_with_free + ham_with_free)
print(f"Chance that an email is spam: {chance_spam:.3f}")
print(f"Chance that it is spam, when we know it contains 'free': {chance_spam_given_free:.3f}")
