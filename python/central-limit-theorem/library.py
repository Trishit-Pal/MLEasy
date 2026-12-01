import numpy as np
import pandas as pd
from scipy import stats

# ---- 1. Stratified and cluster sampling in pandas ----
survey = pd.DataFrame({
    "person": range(1, 13),
    "city": ["North"] * 4 + ["South"] * 4 + ["West"] * 4,
    "score": [70, 75, 80, 85, 60, 65, 70, 75, 82, 86, 90, 94],
})

simple = survey.sample(n=4, random_state=42)
stratified = survey.groupby("city", group_keys=False).sample(n=2, random_state=42)

rng = np.random.default_rng(42)
picked_cities = rng.choice(survey["city"].unique(), size=2, replace=False)
cluster = survey[survey["city"].isin(picked_cities)]

print(f"stratified counts by city: {stratified['city'].value_counts().to_dict()}")
print(f"cluster picked cities: {sorted(picked_cities.tolist())}, rows kept = {len(cluster)}")

# ---- 2. Normal approximation for the sample mean (mu=1, SE=0.20) ----
clt_dist = stats.norm(loc=1.0, scale=0.20)
p_within_1se = float(clt_dist.cdf(1.2) - clt_dist.cdf(0.8))
p_above_2se = float(clt_dist.sf(1.4))
print(f"CLT norm(1.0, 0.20): P(0.8 <= x_bar <= 1.2) = {p_within_1se:.4f}, P(x_bar >= 1.4) = {p_above_2se:.4f}")
