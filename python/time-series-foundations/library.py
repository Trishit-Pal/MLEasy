import numpy as np
from statsmodels.tsa.stattools import acf as sm_acf

series = np.array([1.2, 1.8, 1.5, 0.9, 0.4, -0.3, -0.8, -0.4, 0.2, 0.9, 1.4, 1.9, 1.3, 0.7, 0.1, -0.5])
acf_vals = sm_acf(series, nlags=6, fft=False)[1:].tolist()
print("statsmodels acf 1..6:", [round(v, 4) for v in acf_vals])
