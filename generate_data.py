#!/usr/bin/env python3
"""Generate a deterministic synthetic OHLCV CSV for pipeline testing."""
import numpy as np
import pandas as pd

np.random.seed(42)
N = 10_000
dates = pd.date_range("2020-01-01", periods=N, freq="1h")
log_returns = np.random.normal(0, 0.002, N)
close = 100 * np.exp(np.cumsum(log_returns))
high  = close * (1 + np.abs(np.random.normal(0, 0.001, N)))
low   = close * (1 - np.abs(np.random.normal(0, 0.001, N)))
open_ = np.roll(close, 1); open_[0] = close[0]
volume = np.random.randint(1_000, 50_000, N)

df = pd.DataFrame({"timestamp": dates, "open": open_, "high": high,
                   "low": low, "close": close, "volume": volume})
df = df.round({"open": 4, "high": 4, "low": 4, "close": 4})
df.to_csv("data.csv", index=False)
print(f"Generated data.csv — {N} rows")
