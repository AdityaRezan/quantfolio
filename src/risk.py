"""
risk.py
Risk analysis of the max-Sharpe portfolio:
  - Historical and parametric (Gaussian) Value-at-Risk / CVaR
  - Monte Carlo simulation of 1-year portfolio paths (GBM, correlated)

Usage:
    python src/risk.py
"""

import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats as sps

from data_loader import load_prices, TICKERS
from portfolio import main as optimise

RESULTS = os.path.join(os.path.dirname(__file__), "..", "results")


def main():
    os.makedirs(RESULTS, exist_ok=True)
    weights = optimise()  # max-Sharpe weights (also regenerates frontier plot)

    prices = load_prices()
    rets = np.log(prices / prices.shift(1)).dropna()
    port_ret = rets.values @ weights

    # ---- VaR / CVaR --------------------------------------------------------
    print("\n" + "=" * 60)
    print("Risk metrics for the max-Sharpe portfolio (1-day horizon)")
    print("=" * 60)
    for alpha in (0.95, 0.99):
        hist_var = -np.quantile(port_ret, 1 - alpha)
        cvar = -port_ret[port_ret <= -hist_var].mean()
        z = sps.norm.ppf(1 - alpha)
        param_var = -(port_ret.mean() + z * port_ret.std())
        print(f"{int(alpha * 100)}% VaR  historical: {hist_var * 100:5.2f}%   "
              f"parametric: {param_var * 100:5.2f}%   CVaR: {cvar * 100:5.2f}%")

    # ---- Monte Carlo 1-year paths ------------------------------------------
    n_sims, horizon = 5000, 252
    mu = rets.mean().values
    cov = rets.cov().values
    L = np.linalg.cholesky(cov)
    rng = np.random.default_rng(21)

    finals = np.empty(n_sims)
    sample_paths = []
    for i in range(n_sims):
        z = rng.standard_normal((horizon, len(TICKERS)))
        daily = mu + z @ L.T
        path = np.exp(np.cumsum(daily @ weights))
        finals[i] = path[-1]
        if i < 100:
            sample_paths.append(path)

    print(f"\nMonte Carlo ({n_sims} sims, 1-year horizon):")
    print(f"  median terminal value : {np.median(finals):.3f}x")
    print(f"  5th percentile        : {np.percentile(finals, 5):.3f}x")
    print(f"  95th percentile       : {np.percentile(finals, 95):.3f}x")
    print(f"  P(loss)               : {(finals < 1).mean() * 100:.1f}%")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5.5),
                                   gridspec_kw={"width_ratios": [2, 1]})
    for p in sample_paths:
        ax1.plot(p, lw=0.7, alpha=0.5)
    ax1.axhline(1.0, color="k", ls="--", lw=1)
    ax1.set_xlabel("trading day")
    ax1.set_ylabel("portfolio value (start = 1.0)")
    ax1.set_title("100 sample Monte Carlo paths (1 year)")
    ax1.grid(alpha=0.3)

    ax2.hist(finals, bins=60, color="tab:blue", alpha=0.8)
    ax2.axvline(1.0, color="k", ls="--", lw=1)
    ax2.axvline(np.percentile(finals, 5), color="red", ls="--", lw=1.4,
                label=f"5th pct = {np.percentile(finals, 5):.2f}x")
    ax2.set_xlabel("terminal value")
    ax2.set_title(f"Terminal distribution ({n_sims} sims)")
    ax2.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(RESULTS, "monte_carlo.png"), dpi=130)
    print("\nsaved results/monte_carlo.png")


if __name__ == "__main__":
    main()
