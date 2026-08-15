"""
portfolio.py
Markowitz mean-variance portfolio optimisation via Monte Carlo simulation
of 20,000 random portfolios. Finds max-Sharpe and min-volatility portfolios
and plots the efficient frontier.

Usage:
    python src/portfolio.py
"""

import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from data_loader import load_prices, TICKERS

RESULTS = os.path.join(os.path.dirname(__file__), "..", "results")
RISK_FREE = 0.065  # ~ Indian 10Y G-Sec yield


def portfolio_stats(weights, mean_rets, cov):
    ret = float(weights @ mean_rets) * 252
    vol = float(np.sqrt(weights @ cov @ weights)) * np.sqrt(252)
    sharpe = (ret - RISK_FREE) / vol
    return ret, vol, sharpe


def main(n_portfolios=20000, seed=3):
    os.makedirs(RESULTS, exist_ok=True)
    prices = load_prices()
    rets = np.log(prices / prices.shift(1)).dropna()
    mean_rets = rets.mean().values
    cov = rets.cov().values

    rng = np.random.default_rng(seed)
    w = rng.dirichlet(np.ones(len(TICKERS)), size=n_portfolios)
    stats = np.array([portfolio_stats(wi, mean_rets, cov) for wi in w])
    ret_arr, vol_arr, sharpe_arr = stats[:, 0], stats[:, 1], stats[:, 2]

    i_sharpe = int(np.argmax(sharpe_arr))
    i_minvol = int(np.argmin(vol_arr))

    print("=" * 60)
    print(f"Monte Carlo mean-variance optimisation ({n_portfolios} portfolios)")
    print("=" * 60)
    for label, i in [("Max Sharpe", i_sharpe), ("Min Volatility", i_minvol)]:
        print(f"\n{label} portfolio:")
        print(f"  expected return: {ret_arr[i] * 100:6.2f}% p.a.")
        print(f"  volatility:      {vol_arr[i] * 100:6.2f}% p.a.")
        print(f"  Sharpe ratio:    {sharpe_arr[i]:6.3f}")
        for t, wt in zip(TICKERS, w[i]):
            print(f"    {t:12s} {wt * 100:5.1f}%")

    # equal-weight benchmark
    ew = np.ones(len(TICKERS)) / len(TICKERS)
    ew_ret, ew_vol, ew_sharpe = portfolio_stats(ew, mean_rets, cov)
    print(f"\nEqual-weight benchmark: return {ew_ret * 100:.2f}%, "
          f"vol {ew_vol * 100:.2f}%, Sharpe {ew_sharpe:.3f}")

    # ---- efficient frontier plot -----------------------------------------
    fig, ax = plt.subplots(figsize=(11, 7))
    sc = ax.scatter(vol_arr * 100, ret_arr * 100, c=sharpe_arr, s=6,
                    cmap="viridis", alpha=0.55)
    plt.colorbar(sc, label="Sharpe ratio")
    ax.scatter(vol_arr[i_sharpe] * 100, ret_arr[i_sharpe] * 100, marker="*",
               s=420, c="red", edgecolors="k", label="Max Sharpe", zorder=5)
    ax.scatter(vol_arr[i_minvol] * 100, ret_arr[i_minvol] * 100, marker="D",
               s=140, c="orange", edgecolors="k", label="Min Volatility", zorder=5)
    ax.scatter(ew_vol * 100, ew_ret * 100, marker="s", s=140, c="white",
               edgecolors="k", label="Equal Weight", zorder=5)
    ax.set_xlabel("annualised volatility [%]")
    ax.set_ylabel("annualised expected return [%]")
    ax.set_title("Efficient Frontier — 20,000 simulated portfolios")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(RESULTS, "efficient_frontier.png"), dpi=130)
    print("\nsaved results/efficient_frontier.png")

    return w[i_sharpe]


if __name__ == "__main__":
    main()
