import numpy as np

series = np.array([1.2, 1.8, 1.5, 0.9, 0.4, -0.3, -0.8, -0.4, 0.2, 0.9, 1.4, 1.9, 1.3, 0.7, 0.1, -0.5])

# ---- 1. Sample autocorrelation (lags 1 to 6) ----
mean = float(np.mean(series))
denom = float(np.sum((series - mean) ** 2))
acf = []
for lag in range(1, 7):
    num = float(np.sum((series[lag:] - mean) * (series[:-lag] - mean)))
    acf.append(num / denom)
print("ACF lags 1..6:", [round(v, 4) for v in acf])

# ---- 2. Chronological split + simple forecast baselines ----
train, test = series[:12], series[12:]
naive = np.full(len(test), train[-1])
ma3 = np.full(len(test), float(np.mean(train[-3:])))
naive_mae = float(np.mean(np.abs(test - naive)))
ma3_mae = float(np.mean(np.abs(test - ma3)))
print(f"Naive last value: {train[-1]:.2f} -> MAE = {naive_mae:.4f}")
print(f"3-step moving avg: {np.mean(train[-3:]):.2f} -> MAE = {ma3_mae:.4f}")
