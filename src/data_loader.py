"""
data_loader.py
Generates 5 years of synthetic daily price data for a basket of Indian
large-cap style tickers using correlated Geometric Brownian Motion, so the
project runs fully offline. Swap in yfinance for real data (see README).

Usage:
    python src/data_loader.py
"""

import os
import numpy as np
import pandas as pd

DATA_DIR = os.path.join(os.path.dirname(__file__), "..", "data")

TICKERS = ["INFY", "TCS", "HDFCBANK", "RELIANCE", "TATAMOTORS", "SUNPHARMA"]

# annualised drift and volatility per ticker
MU = np.array([0.14, 0.12, 0.13, 0.15, 0.18, 0.11])
SIGMA = np.array([0.24, 0.21, 0.22, 0.26, 0.38, 0.23])

# sector-style correlation structure (IT pair, banks, energy, auto, pharma)
CORR = np.array([
    [1.00, 0.78, 0.35, 0.30, 0.25, 0.20],
    [0.78, 1.00, 0.33, 0.28, 0.24, 0.22],
    [0.35, 0.33, 1.00, 0.45, 0.38, 0.25],
    [0.30, 0.28, 0.45, 1.00, 0.40, 0.24],
    [0.25, 0.24, 0.38, 0.40, 1.00, 0.20],
    [0.20, 0.22, 0.25, 0.24, 0.20, 1.00],
])

S0 = np.array([1450.0, 3400.0, 1550.0, 2500.0, 450.0, 1100.0])


def generate(n_days=1260, seed=3):
    """~5 trading years of daily prices."""
    rng = np.random.default_rng(seed)
    dt = 1 / 252
    L = np.linalg.cholesky(CORR)
    z = rng.standard_normal((n_days, len(TICKERS))) @ L.T
    rets = (MU - 0.5 * SIGMA ** 2) * dt + SIGMA * np.sqrt(dt) * z
    prices = S0 * np.exp(np.cumsum(rets, axis=0))
    dates = pd.bdate_range(end="2026-08-14", periods=n_days)
    return pd.DataFrame(prices, index=dates, columns=TICKERS).round(2)


def load_prices():
    path = os.path.join(DATA_DIR, "prices.csv")
    if not os.path.exists(path):
        os.makedirs(DATA_DIR, exist_ok=True)
        df = generate()
        df.to_csv(path, index_label="date")
        print(f"generated {path} ({len(df)} rows x {df.shape[1]} tickers)")
    return pd.read_csv(path, index_col="date", parse_dates=True)


if __name__ == "__main__":
    df = load_prices()
    print(df.tail())
